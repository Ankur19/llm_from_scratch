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


def main():

    device = "xpu"

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    ckpt = load_checkpoint(config.model_out_path, device)

    model = Transformer(config.n_embed, config.n_heads, config.context_length, config.vocab_size, config.n_blocks).to(device)

    model.load_state_dict(ckpt["model_state_dict"])

    model.train()


if __name__=="__main__":
    main()

