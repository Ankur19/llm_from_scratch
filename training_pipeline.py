"""
Pretrain the LLM

The most basic training pipeline possible.

The model and the training data streams are abstracted out into separate files.

Consider that the h5 files with tokens are already present (using tiktoken r50k_base)

Inspired from github.com/FareedKhan-dev/train-llm-from-scratch
"""

import os
import numpy as np
import torch
import h5py
import tqdm
import contextlib
import tempfile
import time
import config
import math
import argparse

from collections.abc import Iterator
from model.transformer import Transformer

def batch_iterator(data_path: str,
                   batch_size: int,
                   context_length: int,
                   device: str = "cpu",
                   seed: int = 0
                   ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    
    rng = np.random.default_rng(seed)

    with h5py.File(data_path, 'r') as hdf5_file:

        dataset = hdf5_file['tokens']

        # num tokens in dataset
        length = dataset.shape[0]
        
        # total possible sequences that can be made from the data
        possible_examples = (length-1)//context_length

        # numbers from 0 to possible_examples-1
        example_idxs = np.arange(possible_examples)

        # randomize the indices
        rng.shuffle(example_idxs)

        # start epoch
        epoch = 0
        counter = 0

        while True:
            if counter+batch_size > possible_examples and counter > 0:
                rng.shuffle(example_idxs)
                counter = 0
                epoch +=1

            
            # true indices for the start token of each batch
            indices = example_idxs[counter:counter+batch_size]*context_length

            samples = torch.tensor(np.array([dataset[idx: idx+context_length+1] for idx in indices]))

            xb = samples[:, :context_length].to(device)
            yb = samples[:, 1:context_length+1].to(device)

            counter+=batch_size

            yield xb, yb


@torch.no_grad()
def estimate_loss(model: Transformer, device: str, steps: int) -> dict[str, float]:
    out = {}
    model.eval()

    for p in [config.train_path, config.eval_path]:

        b_iter = batch_iterator(p, config.batch_size, config.context_length, device, int(np.random.randint(0, 2**31-1)))

        losses_eval = []

        for _ in range(steps):

            try:
                xb, yb = next(b_iter)
                _, loss = model(xb, yb)
                losses_eval.append(float(loss.item()))
            except StopIteration:
                break
        split = "train" if p==config.train_path else "eval"

        out[split] = float(np.mean(losses_eval)) if losses_eval else float("nan")

    model.train()
    return out


def save_checkpoint(model, optimizer, device, step, train_loss, dev_loss, losses, save_path):

    payload = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'losses': losses,
            'train_loss': train_loss,
            'dev_loss': dev_loss,
            'step': step,
            'device': device,
            'pytorch_version': torch.__version__,
            'current_lr': optimizer.param_groups[0]["lr"]
            }
    target_dir = os.path.dirname(save_path) or "."
    os.makedirs(target_dir, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        dir=target_dir,
        prefix=f".{os.path.basename(save_path)}.{int(time.time())}.",
        suffix=".tmp",
        delete=False,
    ) as tmp_file:
        tmp_path = tmp_file.name

    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, save_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

def get_lr(step: int, warmup_steps: int = 500) -> float:
    max_lr = config.learning_rate
    min_lr = config.min_lr  # e.g. 3e-5 (0.1 * max_lr)
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, config.train_steps - warmup_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume from config.model_out_path")
    parser.add_argument("--stop_step", type=int, default=None, help="Stop cleanly at this step")
    args = parser.parse_args()

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    
    # I have either cpu or xpu
    device = "xpu" if torch.xpu.is_available() else "cpu"

    # use bf16 for xpu else use float32 for Automatic Mixed Precision
    amp_dtype = torch.bfloat16 if device == "xpu" else torch.float32

    def autocast_ctx():
        if device == "xpu":
            return torch.autocast(device_type=device, dtype=amp_dtype)
        return contextlib.nullcontext()

    print("using device: ", device)

    model = Transformer(config.n_embed, config.n_heads, config.context_length, config.vocab_size, config.n_blocks).to(device)
    
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": config.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=config.learning_rate,
        betas=(0.9, 0.95),
    )

    b_iterator = batch_iterator(config.train_path, config.batch_size, config.context_length, device, config.seed)

    losses: list[float] = []
    start_step = 0

    if args.resume:
        ckpt = torch.load(config.model_out_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        losses = list(ckpt.get("losses", []))
        start_step = int(ckpt["step"]) + 1
        del ckpt
        print(f"Resumed from {config.model_out_path} at step {start_step}")

    end_step = min(config.train_steps, args.stop_step) if args.stop_step is not None else config.train_steps
    if start_step >= end_step:
        print(f"Nothing to run: start_step={start_step} >= end_step={end_step}")
        return

    b_iterator = batch_iterator(
        config.train_path, config.batch_size, config.context_length, device, config.seed + start_step
    )

    pbar = tqdm.tqdm(range(start_step, end_step), initial=start_step, total=end_step)
    last_completed_step = start_step - 1

    for step in pbar:

        try:

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(config.grad_accum):
                xb, yb = next(b_iterator)
                with autocast_ctx():
                    _, loss = model(xb, yb)
                    loss = loss/config.grad_accum
                loss.backward()
                step_loss+=float(loss.item())

            losses.append(step_loss)

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip)
            lr = get_lr(step, config.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()

            if step % config.eval_steps == 0:
                eval_losses = estimate_loss(model, device, config.eval_iters)

                train_loss = eval_losses["train"]
                eval_loss = eval_losses["eval"]

                if step > 0:
                    save_checkpoint(model, optimizer, device, step, train_loss, eval_loss, losses, config.model_out_path)

                print(f"Step: {step}, Train loss: {train_loss}, Eval loss: {eval_loss}")

            last_completed_step = step
        
        except StopIteration:
            print("Training data iterator finished")
            break

    eval_loss = estimate_loss(model, device, 200)
    train_loss = eval_loss["train"]
    dev_loss = eval_loss["eval"]

    save_checkpoint(model, optimizer, device, last_completed_step, train_loss, dev_loss, losses, config.model_out_path)

if __name__=="__main__":
    main()
