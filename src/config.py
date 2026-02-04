# src/config.py
from dataclasses import dataclass

@dataclass(frozen=True)
class TrainConfig:
    # data
    data_path: str = "data/raw/legal_text_classification.csv"
    text_col: str = "case_text"
    max_rows: int | None = 10_000
    val_frac: float = 0.1

    # training
    batch_size: int = 64
    block_size: int = 256
    max_iters: int = 5_000
    eval_interval: int = 500        # <-- important (you had a bug in notebook)
    eval_iters: int = 200
    learning_rate: float = 3e-4
    seed: int = 1337

    # model
    n_embed_dim: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.2
