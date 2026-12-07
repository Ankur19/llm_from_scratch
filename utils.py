import torch
import tiktoken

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

