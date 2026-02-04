# src/bpe_tokenizer.py
from __future__ import annotations
from pathlib import Path
from tokenizers import ByteLevelBPETokenizer

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]

def train_bpe(
    text_path: str,
    out_dir: str = "artifacts/tokenizer",
    vocab_size: int = 8000,
    min_frequency: int = 2,
) -> str:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tok = ByteLevelBPETokenizer()
    tok.train(
        files=[text_path],
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
    )
    tok.save_model(str(out))  # writes vocab.json + merges.txt
    return str(out)

def load_bpe(tokenizer_dir: str = "artifacts/tokenizer") -> ByteLevelBPETokenizer:
    d = Path(tokenizer_dir)
    vocab = d / "vocab.json"
    merges = d / "merges.txt"
    if not vocab.exists() or not merges.exists():
        raise FileNotFoundError(f"Tokenizer files not found in {d}. Train tokenizer first.")
    return ByteLevelBPETokenizer(str(vocab), str(merges))

def encode(tok: ByteLevelBPETokenizer, text: str) -> list[int]:
    return tok.encode(text).ids

def decode(tok: ByteLevelBPETokenizer, ids: list[int]) -> str:
    return tok.decode(ids)
