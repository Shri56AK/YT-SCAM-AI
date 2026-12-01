import pandas as pd

REQUIRED_COLUMNS = {"CONTENT", "CLASS"}

def load_dataset(path):
    """Load, validate, and minimally clean the labelled comment dataset."""
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
    for column in ("CONTENT", "AUTHOR", "VIDEO_NAME"):
        if column not in df.columns:
            df[column] = ""
        df[column] = df[column].fillna("").astype(str)
    df["CLASS"] = pd.to_numeric(df["CLASS"], errors="raise").astype(int)
    if set(df["CLASS"].unique()) != {0, 1}:
        raise ValueError("CLASS must contain exactly two labels: 0 (not spam) and 1 (spam).")
    df = df.drop_duplicates(subset=["CONTENT", "AUTHOR", "VIDEO_NAME", "CLASS"])
    df = df[df["CONTENT"].str.strip().ne("")]
    if df["CLASS"].nunique() != 2 or df["CLASS"].value_counts().min() < 2:
        raise ValueError("Need at least two non-empty examples from each class.")
    return df.reset_index(drop=True)

def combine_text(frame):
    """Combine text fields used by the original notebook."""
    return (
        frame["CONTENT"].fillna("").astype(str) + " " +
        frame["AUTHOR"].fillna("").astype(str) + " " +
        frame["VIDEO_NAME"].fillna("").astype(str)
    ).str.strip()
