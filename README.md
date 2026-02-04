# Transformer-v1


# Transformer Language Model on Legal Text (Byte-Pair Encoding)

This project implements a GPT-style Transformer language model **from scratch in PyTorch**, trained on legal case text using **byte-level Byte Pair Encoding (BPE)** tokenization. The model is evaluated using **loss and perplexity** and demonstrates stable learning on a large real-world text corpus.

The goal of this project is to understand and implement the full language modeling pipeline end-to-end: data preparation, tokenization, model architecture, training, evaluation, and text generation.

---

## 🧠 Key Features
- GPT-style Transformer decoder architecture
- Byte-level BPE tokenizer (trained from data)
- Trained on real legal case text (`case_text` column)
- Evaluation via validation loss and perplexity
- GPU-compatible (tested on Google Colab)

---

## 📂 Data
- Source: Legal case text dataset (not included in repo)
- Text field: `case_text`
- Raw data is excluded from version control
- Tokenizer artifacts are included to ensure reproducibility

---

## 🔤 Tokenization
This project uses **byte-level Byte Pair Encoding (BPE)** via Hugging Face’s `tokenizers` library.

**Why BPE?**
- Shorter sequences than character-level models
- Handles rare legal terms and symbols robustly
- Industry-standard approach (used in GPT-style models)

Tokenizer details:
- Vocabulary size: **8,000**
- Min frequency: **2**
- Artifacts committed: `vocab.json`, `merges.txt`

---

## 🏗 Model Architecture
- Decoder-only Transformer (GPT-style)
- Token + positional embeddings
- Multi-head self-attention with causal masking
- Feed-forward blocks with residual connections
- Layer normalization and dropout

Key hyperparameters:
- Embedding dimension: 384
- Attention heads: 6
- Transformer layers: 6
- Context length (block size): 256

---

## 📈 Training Results

The model was trained for **5,000 steps** on GPU with the following results:

| Step | Train Loss | Val Loss | Val Perplexity |
|-----:|-----------:|---------:|---------------:|
| 0    | 9.15 | 9.15 | 9422 |
| 500  | 4.47 | 4.85 | 127 |
| 1000 | 3.84 | 4.47 | 87 |
| 2000 | 3.10 | 4.18 | 65 |
| 3000 | 2.69 | 4.08 | 59 |
| 4500 | 2.32 | **3.99** | **54.39** |

**Interpretation:**
- Rapid perplexity reduction early in training
- Stable convergence without divergence
- Final perplexity (~54) indicates meaningful language modeling given model size and dataset complexity

---

## How to run:
1. Install dependancies: 
    pip install -r requirements.txt
2. Train: 
    python -m src.train
3. Generate text: 
    python -m src.generate --prompt "The court held that"

## Text Generation
After training, the model can generate legal-style text conditioned on a prompt:

```bash
python -m src.generate --prompt "The court held that" --max_new_tokens 200
```




## References & Acknowledgements

This project was inspired by Andrej Karpathy’s *Neural Networks* / *nanoGPT* educational series, which served as a conceptual foundation for understanding Transformer-based language models and modern NLP systems.

The Transformer architecture implemented in `src/model.py` is based on the original paper **“Attention Is All You Need”** by Vaswani et al. (2017). The model was implemented from scratch in PyTorch to reinforce understanding of self-attention, residual connections, and autoregressive language modeling.

For tokenization, this project uses **Byte Pair Encoding (BPE)** via the Hugging Face `tokenizers` library, specifically the **Byte-Level BPE** variant. This approach enables efficient subword tokenization, robust handling of rare and domain-specific legal terms, and significantly shorter sequence lengths compared to character-level tokenization.
