import torch
import tiktoken
import os

import config
from model.transformer import Transformer

def load_model_from_repo(device: str) -> Transformer:
    try:

        model = Transformer(config.n_embed, config.n_heads, config.context_length, config.vocab_size, config.n_blocks).to(device)

        if os.path.isfile(config.sft_weights_file):
            m = load_checkpoint(config.sft_weights_file, "cpu")
        else:
            m = load_checkpoint(config.model_out_path, "cpu")

        model.load_state_dict(m["model_state_dict"])
        del m

        return model
    except Exception:
        raise


def load_checkpoint(path: str, device: str) -> dict[str, Any]:
    return torch.load(path, map_location=torch.device(device), weights_only=False)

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

    with tempfile.NamedTemporaryFile(
            dir=".",
            prefix=f"{os.path.basename(save_path)}.{int(time.time())}.",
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

def tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("r50k_base")

def encode_chat(ex: list[dict]) -> tuple[list[int], list[int]]:
    ids: list[int] = []
    mask: list[int] = []

    tok = tokenizer()

    for m in ex:
        role = m["role"]

        header_idx = tok.encode_ordinary(config.role_map[role])
        ids.extend(header_idx)
        mask.extend([0] * len(header_idx))

        if len(m["content"]) > 0:
            content_idxs = tok.encode_ordinary(m["content"])
            is_answer = role == "assistant"
            ids.extend(content_idxs)
            mask.extend([1 if is_answer else 0] * len(content_idxs))

            ids.append(config.EOT_ID)
            mask.append(1 if is_answer else 0)
    
    return ids, mask
