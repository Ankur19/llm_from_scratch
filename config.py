"""
All presets for the model
"""


# Variables necessary for running the training pipeline
# --- From model
vocab_size = 50304
context_length = 2048
n_heads = 16
n_embed = 1024
n_blocks = 24
# --- Other
train_path, eval_path = "pile_train.h5", "pile_dev.h5"
model_out_path = "./transformer_weights.pt"
batch_size = 4
grad_accum = 16
train_steps = 20000
eval_steps = 1000
eval_iters = 100

learning_rate = 2e-4
min_lr = 2e-05
weight_decay = 0.1
grad_clip = 1.0
warmup_steps=1000

# sft
sft_weights_file = "sft_weights.pt"

seed = 123

role_map = {"user": "<|user|>\n", "assistant": "<|assistant|>\n", "system": "<|system|>\n"}

# tiktoken r50k_base end-of-text id; the only true special token and our stop token.
EOT_ID = 50256

def print_model_summary(
    vocab_size: int,
    context_length: int,
    n_embed: int,
    n_heads: int,
    n_blocks: int,
    batch_size: int,
    dtype: str = "bf16",        # "fp32", "bf16", or "fp16"
    tie_weights: bool = True,
) -> None:
    # --- 1. Parameter count ---
    tok_emb = vocab_size * n_embed
    pos_emb = context_length * n_embed
    lm_head = (vocab_size if tie_weights else vocab_size * n_embed + vocab_size)

    # Per block: QKV (3C^2, no bias) + attn proj (C^2+C) + MLP (8C^2+5C) + 2x LayerNorm (4C)
    per_block = 12 * (n_embed ** 2) + 10 * n_embed
    backbone = n_blocks * per_block + 2 * n_embed  # + final LayerNorm

    total_params = tok_emb + pos_emb + lm_head + backbone

    # --- 2. Training GPU memory estimate ---
    dtype = dtype.lower()
    if dtype not in ("fp32", "bf16", "fp16"):
        raise ValueError("dtype must be 'fp32', 'bf16', or 'fp16'")

    act_bytes = 4 if dtype == "fp32" else 2  # bytes per activation element

    # Static state: FP32 master weights (4B) + grads (4B) + AdamW m & v (8B)
    # Mixed precision (bf16/fp16) also keeps ~2B/param working copies during autocast
    bytes_per_param = 16 if dtype == "fp32" else 18
    static_mem = total_params * bytes_per_param

    # Activations per block (QKV, MLP 4C, residuals, attention T x T matrices)
    block_act = n_blocks * (12 * batch_size * context_length * n_embed
                            + 2 * batch_size * n_heads * (context_length ** 2)) * act_bytes

    # Logits + cross-entropy gradient (kept in fp32 -> 4 bytes each, x2 for forward + grad)
    logits_mem = 2 * batch_size * context_length * vocab_size * 4

    # +25% headroom for PyTorch allocator / temporary buffers
    total_mem = (static_mem + block_act + logits_mem) * 1.25

    gib = 1024 ** 3
    mib = 1024 ** 2
    print(f"=== Model Summary ({dtype}) ===")
    print(f"Total params:     {total_params:,} ({total_params / 1e6:.2f}M)")
    print(f"  Embeddings+Head:{(tok_emb + pos_emb + lm_head):,} ({(tok_emb + pos_emb + lm_head) / 1e6:.2f}M)")
    print(f"  Backbone:       {backbone:,} ({backbone / 1e6:.2f}M)  [{n_blocks} blocks]")
    print(f"--- Est. Training VRAM (micro-batch={batch_size}, ctx={context_length}) ---")
    print(f"  Weights+AdamW:  {static_mem / mib:7.1f} MiB")
    print(f"  Activations:    {block_act / mib:7.1f} MiB")
    print(f"  Logits (fp32):  {logits_mem / mib:7.1f} MiB")
    print(f"  Recommended:    {total_mem / gib:7.2f} GiB  (incl. ~25% overhead)")


if __name__ == "__main__":
    print_model_summary(
        vocab_size=vocab_size,
        context_length=context_length,
        n_embed=n_embed,
        n_heads=n_heads,
        n_blocks=n_blocks,
        batch_size=batch_size,
        dtype="fp32",
        tie_weights=True,
    )
