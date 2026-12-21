"""build data/cached/metadata_clean.csv from the raw kaggle styles.csv.

the dataset's styles.csv has a few malformed lines (skipped on read) and a few
rows whose image file is missing from the download. those rows are dropped, and
an img_path column pointing at each product's image is added. every later
script reads the cleaned file.

usage: python src/prepare_metadata.py [--out path]   (default data/cached/metadata_clean.csv)
"""
import argparse
from pathlib import Path

import pandas as pd

ML_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ML_DIR / "data" / "raw" / "fashion-dataset"
DEFAULT_OUT = ML_DIR / "data" / "cached" / "metadata_clean.csv"


def clean(styles: pd.DataFrame, img_dir: Path) -> pd.DataFrame:
    """keep rows whose image exists, in their original order, and add img_path."""
    have_image = styles["id"].map(lambda i: (img_dir / f"{i}.jpg").is_file())
    out = styles[have_image].copy()
    out["img_path"] = "images/" + out["id"].astype(str) + ".jpg"
    return out.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    # a few lines in the kaggle file have too many commas; skip them
    styles = pd.read_csv(DATA_DIR / "styles.csv", on_bad_lines="skip")
    cleaned = clean(styles, DATA_DIR / "images")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.out, index=False)
    print(f"styles.csv rows read: {len(styles)}")
    print(f"dropped (no image file): {len(styles) - len(cleaned)}")
    print(f"saved {len(cleaned)} products -> {args.out}")


if __name__ == "__main__":
    main()
