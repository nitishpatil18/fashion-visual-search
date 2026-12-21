"""generate short, user-style text queries from catalog attributes.
one query per val/test product, e.g. "navy blue shirts men" or "women tops".
the queries state a subset of (articleType, baseColour, gender); relevance in the
eval is: gallery items matching every stated attribute. NO torch imports."""

from pathlib import Path
import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parent.parent
CACHE = ML_DIR / "data" / "cached"
SEED = 42
P_COLOUR = 0.75
P_GENDER = 0.60


def main():
    meta = pd.read_csv(CACHE / "metadata_clean.csv").drop_duplicates("id")
    splits = pd.read_csv(CACHE / "splits.csv").drop_duplicates("id")
    df = meta.merge(splits, on="id")
    df = df[df["split"].isin(["val", "test"])]
    df = df.dropna(subset=["articleType", "baseColour", "gender"]).reset_index(drop=True)

    rng = np.random.RandomState(SEED)
    rows = []
    for _, r in df.iterrows():
        art = str(r["articleType"]).lower()
        col = str(r["baseColour"]).lower()
        gen = str(r["gender"]).lower()
        use_col = rng.rand() < P_COLOUR
        use_gen = rng.rand() < P_GENDER
        parts = {"art": art}
        if use_col:
            parts["col"] = col
        if use_gen:
            parts["gen"] = gen
        if use_col and use_gen:
            templates = [f"{col} {art} {gen}", f"{gen} {col} {art}", f"{art} for {gen} in {col}"]
        elif use_col:
            templates = [f"{col} {art}", f"{art} in {col}"]
        elif use_gen:
            templates = [f"{gen} {art}", f"{art} for {gen}"]
        else:
            templates = [art]
        text = templates[rng.randint(len(templates))]
        rows.append({
            "qid": int(r["id"]), "split": r["split"], "text": text,
            "art": r["articleType"],
            "col": r["baseColour"] if use_col else "",
            "gen": r["gender"] if use_gen else "",
        })
    out = pd.DataFrame(rows)
    out.to_csv(CACHE / "short_queries.csv", index=False)
    print(f"saved {len(out)} queries -> {CACHE / 'short_queries.csv'}")
    print(out["split"].value_counts().to_dict())
    print(out["text"].sample(8, random_state=1).tolist())


if __name__ == "__main__":
    main()
