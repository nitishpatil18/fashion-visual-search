"""serve-parity eval: does the reranker still help when it only gets the
features that exist at query time? run from ml-service/ with the venv active."""

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from tqdm import tqdm

ML_DIR = Path(__file__).resolve().parent.parent
CACHE = ML_DIR / "data" / "cached"
MODELS = ML_DIR / "models"
TOP_K_CANDIDATES = 100
KS = (1, 5, 10, 20)


def metrics(retrieved, relevant, k):
    top = retrieved[:k]
    hits = len(set(top) & relevant)
    recall = hits / len(relevant)
    dcg = sum(1.0 / np.log2(i + 2) for i, x in enumerate(top) if x in relevant)
    ideal = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal))
    return recall, dcg / idcg


def main():
    meta = pd.read_csv(CACHE / "metadata_clean.csv")
    caps = pd.read_csv(CACHE / "captions.csv").drop_duplicates("id").set_index("id")["caption"]
    img_ids = np.load(CACHE / "clip_image_ids.npy")
    txt_ids = np.load(CACHE / "clip_text_ids.npy")
    assert np.array_equal(img_ids, txt_ids), "image/text id order differs"
    img_emb = np.load(CACHE / "clip_image_embeddings.npy")
    txt_emb = np.load(CACHE / "clip_text_embeddings.npy")
    img_p = np.load(CACHE / "img_projected.npy")
    txt_p = np.load(CACHE / "txt_projected.npy")
    id_to_idx = {int(v): k for k, v in enumerate(img_ids)}

    m = meta.drop_duplicates("id").set_index("id").reindex(img_ids)
    art = m["articleType"].astype(str).to_numpy()
    color = m["baseColour"].astype(str).to_numpy()
    gender = m["gender"].astype(str).to_numpy()
    season = m["season"].fillna("").astype(str).to_numpy()
    usage = m["usage"].fillna("").astype(str).to_numpy()
    cap_tokens = [set(str(caps.get(int(i), "")).lower().split()) for i in img_ids]

    eval_set = pd.read_csv(CACHE / "eval_set.csv")
    booster = lgb.Booster(model_file=str(MODELS / "reranker.txt"))

    modes = ["proj only (no rerank)", "rerank, leaky features", "rerank, serve-time features"]
    res = {n: {"r": {k: [] for k in KS}, "n": {k: [] for k in KS}} for n in modes}

    for _, row in tqdm(eval_set.iterrows(), total=len(eval_set), desc="eval"):
        qid = int(row["id"])
        relevant = set(int(x) for x in row["relevant_ids_str"].split("|")) - {qid}
        if not relevant:
            continue
        qi = id_to_idx[qid]

        sims_proj = img_p @ txt_p[qi]
        sims_proj[qi] = -np.inf
        top = np.argpartition(-sims_proj, TOP_K_CANDIDATES)[:TOP_K_CANDIDATES]
        top = top[np.argsort(-sims_proj[top])]
        sims_base = img_emb @ txt_emb[qi]

        qt = cap_tokens[qi]
        co = np.array([
            len(qt & cap_tokens[c]) / len(qt | cap_tokens[c]) if qt and cap_tokens[c] else 0.0
            for c in top
        ], dtype=np.float32)
        proj = sims_proj[top]
        base = sims_base[top]
        zeros = np.zeros(len(top), dtype=np.float32)

        s_ok = (season[top] == season[qi]) & (season[qi] != "") & (season[top] != "")
        u_ok = (usage[top] == usage[qi]) & (usage[qi] != "") & (usage[top] != "")
        f_leaky = np.stack([
            proj, base,
            (art[top] == art[qi]), (color[top] == color[qi]), (gender[top] == gender[qi]),
            s_ok, u_ok, co,
        ], axis=1).astype(np.float32)
        f_serve = np.stack([proj, base, zeros, zeros, zeros, zeros, zeros, co], axis=1).astype(np.float32)

        ids = img_ids[top]
        orders = {
            modes[0]: ids.tolist(),
            modes[1]: ids[np.argsort(-booster.predict(f_leaky))].tolist(),
            modes[2]: ids[np.argsort(-booster.predict(f_serve))].tolist(),
        }
        for name, retrieved in orders.items():
            for k in KS:
                r, n = metrics(retrieved, relevant, k)
                res[name]["r"][k].append(r)
                res[name]["n"][k].append(n)

    rows = []
    for name in modes:
        row = {"mode": name}
        for k in KS:
            row[f"recall@{k}"] = round(float(np.mean(res[name]["r"][k])), 4)
        for k in KS:
            row[f"ndcg@{k}"] = round(float(np.mean(res[name]["n"][k])), 4)
        rows.append(row)
    print()
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nqueries evaluated: {len(res[modes[0]]['r'][KS[0]])}")


if __name__ == "__main__":
    main()
