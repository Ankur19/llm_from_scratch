import torch
import torch.nn as nn
import torch.nn.functional as F
from collections.abc import Iterator
import json
import numpy as np

import config
import utils
from model.transformer import Transformer

dpo_lr = 2e-6
beta = 0.1
batch_size = 4
grad_accum=4
num_epochs = 2
train_file = "./preferences.jsonl"
test_file = "./preferences_test.jsonl"

eval_iters = 50

def encode_preference_pair(
    prompt: str,
    chosen: str,
    rejected: str,
    max_len: int,
) -> tuple[list[int], list[int], list[int], list[int]] | None:
    """Encode a (prompt, chosen, rejected) pair up to max_len (no padding)."""
    tok = utils.tokenizer()

    prompt_ids, _ = utils.encode_chat([
        {"role": "user", "content": prompt.strip()},
        {"role": "assistant", "content": ""},
    ])
    c_resp = tok.encode_ordinary(chosen.strip()) + [config.EOT_ID] if chosen.strip() else []
    r_resp = tok.encode_ordinary(rejected.strip()) + [config.EOT_ID] if rejected.strip() else []

    max_prompt = max(max_len - max(len(c_resp), len(r_resp)), max_len // 2)
    shared = prompt_ids[-max_prompt:]
    budget = max_len - len(shared)

    c_kept = c_resp[:budget]
    r_kept = r_resp[:budget]

    if not c_kept or not r_kept or c_kept == r_kept:
        return None

    c_ids, c_mask = shared + c_kept, [0] * len(shared) + [1] * len(c_kept)
    r_ids, r_mask = shared + r_kept, [0] * len(shared) + [1] * len(r_kept)
    return c_ids, c_mask, r_ids, r_mask


def collate_batch(
    pairs: list[tuple[list[int], list[int], list[int], list[int]]],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dynamically pad a batch of encoded pairs to the longest sequence in this batch."""
    L = max(max(len(c_ids), len(r_ids)) for c_ids, _, r_ids, _ in pairs)
    pad = lambda seq, fill: seq + [fill] * (L - len(seq))

    c_ids = [pad(c, config.EOT_ID) for c, _, _, _ in pairs]
    c_mk  = [pad(cm, 0)     for _, cm, _, _ in pairs]
    r_ids = [pad(r, config.EOT_ID) for _, _, r, _ in pairs]
    r_mk  = [pad(rm, 0)     for _, _, _, rm in pairs]

    to_t = lambda x: torch.tensor(x, dtype=torch.long, device=device)
    return to_t(c_ids), to_t(c_mk), to_t(r_ids), to_t(r_mk)

def batch_iterator(path: str, batch_size: int, max_len: int, device: str) -> Iterator[dict]:
    with open(path, "r") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    pairs = [p for r in rows if (p := encode_preference_pair(r["prompt"], r["chosen"], r["rejected"], max_len)) is not None]

    rng = np.random.default_rng(config.seed)

    epoch = 0
    while True:
        idxs = np.arange(len(pairs))
        rng.shuffle(idxs)

        for s in range(0, len(idxs) - batch_size + 1, batch_size):
            batch = [pairs[i] for i in idxs[s : s+batch_size]]
            yield (*collate_batch(batch, device), epoch)
        epoch +=1

def sequence_logprob(logits: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    targets = tokens[:, 1:]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (token_lp * mask[:, 1:].float()).sum(dim=-1)

def dpo_loss(model, ref_model, c_ids, c_mk, r_ids, r_mk, beta: float = 0.1):
    c_logits, _ = model(c_ids[:, :-1])
    r_logits, _ = model(r_ids[:, :-1])

    margin = sequence_logprob(c_logits, c_ids, c_mk) - sequence_logprob(r_logits, r_ids, r_mk)

    with torch.no_grad():
        rc_logits, _ = ref_model(c_ids[:, :-1])
        rr_logits, _ = ref_model(r_ids[:, :-1])

        ref_margin = sequence_logprob(rc_logits, c_ids, c_mk) - sequence_logprob(rr_logits, r_ids, r_mk)

    delta = margin - ref_margin

    loss = -F.logsigmoid(beta * delta).mean()
    acc = (delta > 0).float().mean()

    return loss, acc

@torch.no_grad()
def estimate_dpo_loss(model, ref_model, eval_it, device: str, beta: float, eval_iters: int = 20):
    model.eval()
    losses, accs = [], []
    for _ in range(eval_iters):
        c_ids, c_mk, r_ids, r_mk, _ = next(eval_it)
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            loss, acc = dpo_loss(model, ref_model, c_ids, c_mk, r_ids, r_mk, beta=beta)
        losses.append(loss.item())
        accs.append(acc.item())
    model.train()
    return float(np.mean(losses)), float(np.mean(accs))

def main():

    device = "xpu"
    
    ref_model = utils.load_model_from_repo(device).to(device=device, dtype=torch.bfloat16).eval()
    ref_model.requires_grad_(False)

    model = utils.load_model_from_repo(device).train()

    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]

    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}], lr=dpo_lr, betas=(0.9, 0.95))

    it = batch_iterator(train_file, batch_size, config.context_length, device)
    eval_it = batch_iterator(test_file, batch_size, config.context_length, device)
    best_eval_loss = float("inf")
    step = 0

    while True:
        optimizer.zero_grad(set_to_none=True)
        step_loss, step_acc = 0.0, 0.0

        for _ in range(grad_accum):
            c_ids, c_mk, r_ids, r_mk, epoch = next(it)
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                loss, acc = dpo_loss(model, ref_model, c_ids, c_mk, r_ids, r_mk, beta=beta)
                loss = loss/grad_accum
                acc = acc/grad_accum
            loss.backward()
            step_loss +=loss.item()
            step_acc += acc.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 50 == 0:
            eval_loss, eval_acc = estimate_dpo_loss(model, ref_model, eval_it, device, beta=beta)
            print(
                f"epoch {epoch} | step {step} | "
                f"train {step_loss:.4f} ({step_acc:.1%}) | "
                f"eval {eval_loss:.4f} ({eval_acc:.1%})"
            )
            if eval_loss < best_eval_loss:
                best_eval_loss = eval_loss
                torch.save({"model_state_dict": model.state_dict()}, "best_dpo_weights.pt")
        if epoch >= num_epochs:
            break
        step += 1

if __name__=="__main__":
    main()
