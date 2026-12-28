import torch

def precompute_rope(max_seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:

    assert head_dim % 2 == 0

    half = head_dim / 2

    freqs = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32)/ half))

    positions = torch.arange(max_seq_len, dtype=torch.float32)

    angles = torch.outer(positions, freqs)

    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]

    return cos, sin

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:

    half = x.shape[-1] // 2

    x1, x2 = x[..., :half], x[...,half:]

    c = cos.to(x.dtype)
    s = sin.to(x.dtype)

    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)

