"""
SFT(Supervised Fine Tuning) on the pretrained .pt model that was trained on The Pile.

This is an independent script that can be run with *.pt file as input.
"""

from utils import load_checkpoint
from model.transformer import Transformer
import config
import numpy as np
import h5py
import random
import torch
import torch.nn.functional as F


sft_lr = 1e-05
train_file = "sft_packed.h5"
dev_file = "sft_dev_packed.h5"

sft_weights_file = "sft_weights.pt"

def sft_batch_iterator(file_name, batch_size, device):
    rng = np.random.default_rng(config.seed)

    with h5py.File(file_name, 'r') as f:
        tokens = f["tokens"]
        masks = f["loss_mask"]

        idxs = np.arange(0, tokens.shape[0], 1)
        epoch = 0

        while True:
            rng.shuffle(idxs)
            for start in range(0, len(idxs) - batch_size + 1, batch_size):
                batch = np.sort(idxs[start:start+batch_size])

                tk = torch.tensor(np.asarray(tokens[batch]), dtype=torch.long, device=device)
                mk = torch.tensor(np.asarray(masks[batch]), dtype=torch.long, device=device)

                yield tk, mk, epoch
            epoch += 1
    return

def sft_loss(logits: torch.Tensor, tokens: torch.tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    targets = tokens[:, 1:].clone()
    targets[loss_mask[:, 1:]==0] = -100 # ignore token
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

@torch.no_grad
def estimate_sft_loss(model, dev_file, batch_size, device, eval_iters=20):
    model.eval()
    it = sft_batch_iterator(dev_file, batch_size, device)
    losses = []
    for _ in range(eval_iters):
        tk, mk, _ = next(it)
        logits, _ = model(tk[:, :-1])
        losses.append(sft_loss(logits, tk, mk).item())
    model.train()
    return float(np.mean(losses))

def main():

    device = "xpu"

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    
    # load into cpu and then later after applying to model, delete
    ckpt = load_checkpoint(config.model_out_path, "cpu")

    model = Transformer(config.n_embed, config.n_heads, config.context_length, config.vocab_size, config.n_blocks).to(device)

    model.load_state_dict(ckpt["model_state_dict"])

    del ckpt

    model.train()

    def adam_param_groups(decay):
        apply_decay = []
        donot_apply = []
        for p in model.parameters():
            if not p.requires_grad:
                continue
            (apply_decay if p.dim() >= 2 else donot_apply).append(p)

        return [{"params": apply_decay, "weight_decay": decay}, {"params": donot_apply, "weight_decay": 0.0}]

    optimizer = torch.optim.AdamW(adam_param_groups(0.0), lr=sft_lr, betas=(0.9, 0.95))

    train_iter = sft_batch_iterator(train_file, config.batch_size, device)

    num_epochs = 3

    total_steps = 10000

    dev_steps = 100

    for step in range(total_steps):
        tk, mk, epoch = next(train_iter)
        if epoch >=num_epochs:
            break

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            logits, _ = model(tk[:, :-1])
            loss = sft_loss(logits, tk, mk)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % dev_steps == 0:
            dev_loss = estimate_sft_loss(model, dev_file, config.batch_size, device)
            print(f"epoch {epoch} | step {step} | train {loss.item():.4f} | dev {dev_loss:.4f}")

    torch.save({"model_state_dict": model.state_dict()}, sft_weights_file)

if __name__=="__main__":
    main()

