import torch
import torch.nn as nn
from collections.abc import Iterator
import json
import numpy as np

import config
import utils
from model.transformer import Transformer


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

    rng = np.random.default_rng(config.seed)

    while True:
        idxs = np.arange(len(rows))
        rng.shuffle(idxs)

        for s in range(0, len(idxs) - batch_size + 1, batch_size):
            batch = [encode_preference_pair(rows[i]["prompt"], rows[i]["chosen"], rows[i]["rejected"], max_len) for i in idxs[s : s+batch_size]]
            yield collate_batch(batch, device)


def main():

    device = "xpu"
    
    ref_model = utils.load_model_from_repo(device).to(device=device, dtype=torch.bfloat16).eval()
    model = utils.load_model_from_repo(device)




if __name__=="__main__":
    main()
