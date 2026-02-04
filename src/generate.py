# src/generate.py
from __future__ import annotations

import argparse
import torch

from src.config import TrainConfig
from src.tokenizer import load_bpe, encode, decode
from src.model import TransformerLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--ckpt", type=str, default="artifacts/model.pt")
    args = parser.parse_args()

    cfg = TrainConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) Load tokenizer
    tok = load_bpe("artifacts/tokenizer")
    vocab_size = tok.get_vocab_size()

    # 2) Build model + load weights
    model = TransformerLM(
        vocab_size=vocab_size,
        block_size=cfg.block_size,
        n_embed_dim=cfg.n_embed_dim,
        n_head=cfg.n_head,
        n_layer=cfg.n_layer,
        dropout=cfg.dropout,
    ).to(device)

    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # 3) Encode prompt
    if args.prompt.strip() == "":
        idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    else:
        prompt_ids = encode(tok, args.prompt)
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # 4) Generate
    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=args.max_new_tokens)[0].tolist()

    # 5) Decode
    print(decode(tok, out))


if __name__ == "__main__":
    main()
