"""
Download and prepare the train and eval set for SFT
"""

import config
from datasets import load_dataset
from utils import tokenizer
import numpy as np

role_map = {"user": "<|user|>\n", "assistant": "<|assistant|>\n", "system": "<|system|>\n"}

# tiktoken r50k_base end-of-text id; the only true special token and our stop token.
EOT_ID = 50256

def alpaca_to_messages(ex: dict) -> list[dict]:
    instr = ex["instruction"].strip()
    inp = (ex.get("input") or "").strip()
    user = f"{instr}\n\n{inp}" if inp else instr
    return [{"role": "user", "content": user}, {"role": "assistant", "content": ex["output"].strip()}]

def encode_chat(ex: list[dict]) -> tuple[list[int], list[int]]:
    ids: list[int] = []
    mask: lost[int] = []

    tok = tokrnizer()

    for m in ex:
        role = m["role"]

        header_idx = tok.encode_ordinary(role_map[role])
        ids.extend(header_idx)
        mask.extend([0] * len(header_idx))

        if len(m["content"]) > 0:
            content_idxs = tok.encode_ordinary(m["content"])
            is_answer = role == "assistant"
            ids.extend(content_idxs)
            mask.extend([1 if is_answer else 0] * len(content_idxs))

            ids.append(EOT_ID)
            mask.append(1 if is_answer else 0)

def pack_examples(examples: list[tuple[list[int], list[int]]], context_length: int) -> tuple[np.ndarray, np.ndarray]:

    flat_ids: list[int] = []
    flat_mask: list[int] = []

    for ids, mask in examples:
        flat_ids.extend(ids)
        flat_mask.extend(mask)

    n_rows = len(flat_ids) // context_length

    ids_arr = np.asarray(flat_ids[:n_rows*context_length], dtype=np.int32).reshape(n_rows, context_length)
    mask_arr = np.asarray(flat_mask[:n_rows*context_length], dtype=np.int32).restape(n_rows, context_length)

    return ids_arr, mask_arr



def main():
    context_length = config.context_length
    
    examples: list[tuple[list[int], list[int]]] = []

    alpaca = load_dataset("tatsu-lab/alpaca", split="train")
    
    n_kept, n_skipped = 0, 0
    
    for ex in alpaca:
        msg = alpaca_to_messages(ex)
        ids, mask = encode_chat(msg)

        if len(ids) <= context_length and sum(mask) > 0:
            examples.append((ids, mask))
            n_kept+=1
        else:
            n_skipped+=1

    rng = np.random.default_rng(config.seed)
    rng.shuffle(examples)

    # 2% split
    n_dev = max(1, int(len(examples) * 0.02))

    dev, train = examples[:n_dev], examples[n_dev:]




if __name__=="__main__":
    main()
