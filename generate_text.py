"""
Generate text using the transformer_weights.pt file generated from training
"""
import torch
import os
import tiktoken
import argparse
import config

from model.transformer import Transformer



vocab_size = 50304
context_length = 128
n_heads = 8
n_embed = 128
n_blocks = 6


def tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("r50k_base")

def load_checkpoint(path: str, device: str) -> dict[str, Any]:
    return torch.load(path, map_location=torch.device(device), weights_only=False)

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from pretrained checkpoint.")

    parser.add_argument("--model_path", type=str, default="./transformer_weights.pt", help="Path to saved '*.pt' model checkpoint.")
    parser.add_argument("--sft_weights_path", type=str, default = "", help="Path to saved '*.pt' sft weights")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling termerature during token generation.")
    parser.add_argument("--top_k", type=int, default=50, help="sample from K most likely next tokens.")
    parser.add_argument("--max_new_tokens", type=int, default=100, help="Maximum number of tokens to generate.")
    parser.add_argument("--input_text", type=str, default="Once upon a time,", help="The input text to the model.")
    parser.add_argument("--device", type=str, default="xpu", help="Device to use for token generation.")

    args = parser.parse_args()

    ckpt = load_checkpoint(args.model_path, args.device)

    state_dict = ckpt["model_state_dict"]
    if args.sft_weights_path != "":
        sft_weights = load_checkpoint(args.sft_weights_path, args.device)
        state_dict = sft_weights["model_state_dict"]

    model = Transformer(n_embed, n_heads, context_length, vocab_size, n_blocks).to(args.device)

    model.load_state_dict(state_dict)
    model.eval()

    tok = tokenizer()

    input_text = args.input_text
    if args.sft_weights_path != "":
        input_text = f"{config.role_map['user']}{input_text}"

    prompt_ids = tok.encode_ordinary(input_text)
    if args.sft_weights_path != "":
        prompt_ids = prompt_ids + [config.EOT_ID] + tok.encode_ordinary(config.role_map["assistant"])

    idx = torch.tensor([prompt_ids], device=args.device, dtype=torch.long)

    out = None

    with torch.no_grad():
        out = model.generate(idx, args.max_new_tokens, args.temperature, args.top_k)
    

    main_toks = out[0].tolist()

    main_toks = [int(i) for i in main_toks if 0 <= int(i) < tok.n_vocab]

    text = tok.decode(main_toks)
    print(f"Input: {args.input_text}, Output: {text}")

if __name__ == "__main__":
    main()
