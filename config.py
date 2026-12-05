"""
All presets for the model
"""


# Variables necessary for running the training pipeline
# --- From model
vocab_size = 50304
context_length = 128
n_heads = 8
n_embed = 128
n_blocks = 6
# --- Other
train_path, eval_path = "pile_train.h5", "pile_dev.h5"
model_out_path = "./transformer_weights.pt"
batch_size = 8
grad_accum = 8
train_steps = 20000
eval_steps = 1000
eval_iters = 100

learning_rate = 5e-4
optimizer = "adamw"
lr_schedule = "cosine"
min_lr = 5e-05
weight_decay = 0.1
decay_step = 16000
grad_clip = 1.0


seed = 123
