import torch
import torch.nn as nn

import config
import utils
from model.transformer import Transformer


def main():

    device = "xpu"
    
    ref_model = utils.load_model_from_repo(device).to(device=device, dtype=torch.bfloat16).eval()
    model = utils.load_model_from_repo(device)




if __name__=="__main__":
    main()
