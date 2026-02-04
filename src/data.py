import pandas as pd


def load_case_text(data_path: str, text_col: str = "case_text", max_rows: int | None = None) -> str:    
    if data_path.endswith(".csv"):
        df = pd.read_csv(data_path)
    else:
        raise ValueError("Unsupported file type. Use .csv files only.")

    s = df[text_col].dropna().astype(str)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    if max_rows is not None:
        s = s.iloc[:max_rows]
    return "\n".join(s.tolist())


from pathlib import Path

def write_text_file(text: str, out_path: str = "data/processed/train_text.txt") -> str:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return str(p)
