# src/train.py
from __future__ import annotations

import logging
import math
import os
from pathlib import Path

import torch

from src.config import TrainConfig
from src.data import load_case_text, write_text_file
from src.tokenizer import train_bpe, load_bpe, encode
from src.model import TransformerLM

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    """
    data: 1D tensor of token ids
    returns x, y shaped [B, T]
    """
    if len(data) <= block_size + 1:
        raise ValueError(f"Not enough tokens ({len(data)}) for block_size={block_size}.")

    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: torch.nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    cfg: TrainConfig,
    device: str,
):
    model.eval()
    out = {}
    for split, split_data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            xb, yb = get_batch(split_data, cfg.block_size, cfg.batch_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def ensure_bpe_tokenizer(text: str, vocab_size: int = 8000, min_frequency: int = 2) -> int:
    """
    Writes text to data/processed/train_text.txt, trains BPE tokenizer if needed,
    and returns vocab_size from trained tokenizer.
    """
    text_path = write_text_file(text, "data/processed/train_text.txt")

    tok_dir = Path("artifacts/tokenizer")
    vocab_file = tok_dir / "vocab.json"
    merges_file = tok_dir / "merges.txt"

    if not (vocab_file.exists() and merges_file.exists()):
        logging.info("Training BPE tokenizer...")
        train_bpe(
            text_path=text_path,
            out_dir=str(tok_dir),
            vocab_size=vocab_size,
            min_frequency=min_frequency,
        )
        logging.info(f"Saved tokenizer to {tok_dir}")

    tok = load_bpe(str(tok_dir))
    return tok.get_vocab_size()


def main():
    cfg = TrainConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(cfg.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    # 1) Load and combine text from dataset
    text = load_case_text(cfg.data_path, cfg.text_col, cfg.max_rows)

    # 2) Train / load BPE tokenizer
    vocab_size = ensure_bpe_tokenizer(text, vocab_size=8000, min_frequency=2)
    tok = load_bpe("artifacts/tokenizer")

    # 3) Encode full text to token ids
    ids = encode(tok, text)
    data = torch.tensor(ids, dtype=torch.long)

    # 4) Train/val split
    n_val = max(1, int(cfg.val_frac * len(data)))
    train_data = data[:-n_val]
    val_data = data[-n_val:]

    logging.info(f"device={device}")
    logging.info(f"vocab_size={vocab_size}")
    logging.info(f"tokens: train={len(train_data):,} | val={len(val_data):,}")

    # 5) Model
    model = TransformerLM(
        vocab_size=vocab_size,
        block_size=cfg.block_size,
        n_embed_dim=cfg.n_embed_dim,
        n_head=cfg.n_head,
        n_layer=cfg.n_layer,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    # 6) Output dir
    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    ckpt_path = out_dir / "model.pt"

    # 7) Train loop
    for step in range(cfg.max_iters):
        if step % cfg.eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, cfg, device)
            val_loss = losses["val"]
            val_ppl = math.exp(val_loss) if val_loss < 20 else float("inf")
            logging.info(
                f"step {step:>6} | train loss {losses['train']:.4f} | "
                f"val loss {val_loss:.4f} | val ppl {val_ppl:.2f}"
            )

        xb, yb = get_batch(train_data, cfg.block_size, cfg.batch_size, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # 8) Save checkpoint
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg.__dict__,
            "vocab_size": vocab_size,
        },
        ckpt_path,
    )
    logging.info(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
