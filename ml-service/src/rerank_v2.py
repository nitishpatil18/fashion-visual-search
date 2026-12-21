"""reranker v2 with an honest protocol. NO torch imports.

protocol
- gallery = one split only (val for training the reranker, test for final eval),
  so every candidate is an image the projection heads never trained on
- relevant = other gallery items sharing (articleType, baseColour, gender) with the query
- reranker features exist at serve time only: no label-defining match features

run from ml-service/ with the venv active.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from tqdm import tqdm

ML_DIR = Path(__file__).resolve().parent.parent
CACHE = ML_DIR / "data" / "cached"
MODELS = ML_DIR / "models"
TOP = 100
KS = (1, 5, 10, 20)
FEATURES = ["proj_sim", "base_sim", "proj_gap", "jaccard", "coverage", "rank"]
SEED = 42


def load():
    meta = pd.read_csv(CACHE / "metadata_clean.csv").drop_duplicates("id").set_index("id")
    splits = pd.read_csv(CACHE / "splits.csv").drop_duplicates("id").set_index("id")["split"]
    caps = pd.read_csv(CACHE / "captions.csv").drop_duplicates("id").set_index("id")["caption"]
    ids = np.load(CACHE / "clip_image_ids.npy")
    assert np.array_equal(ids, np.load(CACHE / "clip_text_ids.npy"))
    m = meta.reindex(ids)
    key = (m["articleType"].astype(str) + "|" + m["baseColour"].astype(str) + "|" + m["gender"].astype(str)).to_numpy()
    valid = m[["articleType", "baseColour", "gender"]].notna().all(axis=1).to_numpy()
    return {
        "ids": ids,
        "img_emb": np.load(CACHE / "clip_image_embeddings.npy"),
        "txt_emb": np.load(CACHE / "clip_text_embeddings.npy"),
        "img_p": np.load(CACHE / "img_projected.npy"),
        "txt_p": np.load(CACHE / "txt_projected.npy"),
        "key": key,
        "valid": valid,
        "split": splits.reindex(ids).to_numpy(),
        "tokens": [set(str(caps.get(int(i), "")).lower().split()) for i in ids],
    }


def build(D, split_name):
    g = np.where((D["split"] == split_name) & D["valid"])[0]
    gkeys = D["key"][g]
    counts = pd.Series(gkeys).value_counts().to_dict()
    pos = {int(i): p for p, i in enumerate(g)}
    gi_p = D["img_p"][g]
    gi_b = D["img_emb"][g]
    K = max(KS)

    out = {k: [] for k in ["X", "X_old", "y", "n_rel", "flags_base"]}
    for qi in tqdm([int(i) for i in g if counts[D["key"][i]] >= 2], desc=f"build {split_name}"):
        p = pos[qi]
        qkey = D["key"][qi]
        sp = gi_p @ D["txt_p"][qi]
        sb = gi_b @ D["txt_emb"][qi]
        sp[p] = -np.inf
        sb[p] = -np.inf

        top = np.argpartition(-sp, TOP)[:TOP]
        top = top[np.argsort(-sp[top])]
        topb = np.argpartition(-sb, K)[:K]
        topb = topb[np.argsort(-sb[topb])]

        qt = D["tokens"][qi]
        jac = np.zeros(TOP, dtype=np.float32)
        cov = np.zeros(TOP, dtype=np.float32)
        if qt:
            for j, c in enumerate(top):
                ct = D["tokens"][g[c]]
                if ct:
                    inter = len(qt & ct)
                    jac[j] = inter / len(qt | ct)
                    cov[j] = inter / len(qt)
        sp_top = sp[top]
        zeros = np.zeros(TOP, dtype=np.float32)
        out["X"].append(np.stack([sp_top, sb[top], sp_top - sp_top[0], jac, cov, np.arange(TOP)], axis=1).astype(np.float32))
        out["X_old"].append(np.stack([sp_top, sb[top], zeros, zeros, zeros, zeros, zeros, jac], axis=1).astype(np.float32))
        out["y"].append((gkeys[top] == qkey).astype(np.int32))
        out["n_rel"].append(counts[qkey] - 1)
        out["flags_base"].append((gkeys[topb] == qkey).astype(np.int32))
    return out


def metrics_for(flags_list, n_rel_list):
    res = {f"recall@{k}": [] for k in KS}
    res.update({f"precision@{k}": [] for k in KS})
    res.update({f"ndcg@{k}": [] for k in KS})
    res.update({f"map@{k}": [] for k in KS})
    for flags, n_rel in zip(flags_list, n_rel_list):
        for k in KS:
            f = flags[:k]
            hits = int(f.sum())
            res[f"recall@{k}"].append(hits / n_rel)
            res[f"precision@{k}"].append(hits / k)
            dcg = float((f / np.log2(np.arange(len(f)) + 2)).sum())
            ideal = min(n_rel, k)
            idcg = float((1.0 / np.log2(np.arange(ideal) + 2)).sum())
            res[f"ndcg@{k}"].append(dcg / idcg)
            cum = np.cumsum(f)
            ap = float((cum / (np.arange(len(f)) + 1) * f).sum()) / ideal
            res[f"map@{k}"].append(ap)
    return {k: float(np.mean(v)) for k, v in res.items()}


def rank_flags(booster, Xs, ys, feature_count):
    X = np.concatenate(Xs, axis=0)[:, :feature_count]
    scores = booster.predict(X).reshape(len(Xs), TOP)
    return [y[np.argsort(-s)] for s, y in zip(scores, ys)]


def main():
    D = load()
    val = build(D, "val")
    test = build(D, "test")
    print(f"val queries: {len(val['y'])}, test queries: {len(test['y'])}")
    print(f"val positive rate in top-{TOP}: {np.mean(np.concatenate(val['y'])):.4f}")

    def fit(idx):
        X = np.concatenate([val["X"][i] for i in idx], axis=0)
        y = np.concatenate([val["y"][i] for i in idx], axis=0)
        r = lgb.LGBMRanker(
            objective="lambdarank", n_estimators=200, learning_rate=0.05,
            num_leaves=31, min_child_samples=50, subsample=0.9, subsample_freq=1,
            colsample_bytree=0.9, random_state=SEED, n_jobs=4, verbose=-1,
        )
        r.fit(X, y, group=[TOP] * len(idx))
        return r

    # sanity check on held-out val queries (test untouched)
    n_val = len(val["y"])
    hold = np.arange(n_val) % 5 == 0
    tr_idx, ho_idx = np.where(~hold)[0], np.where(hold)[0]
    chk = fit(tr_idx)
    ho_flags = rank_flags(chk.booster_, [val["X"][i] for i in ho_idx], [val["y"][i] for i in ho_idx], len(FEATURES))
    ho_proj = [val["y"][i] for i in ho_idx]
    ho_nrel = [val["n_rel"][i] for i in ho_idx]
    m_proj = metrics_for(ho_proj, ho_nrel)
    m_new = metrics_for(ho_flags, ho_nrel)
    print(f"\nval holdout ({len(ho_idx)} queries) recall@10: proj {m_proj['recall@10']:.4f} -> v2 {m_new['recall@10']:.4f}")

    # final fit on all val, evaluate on test once
    final = fit(np.arange(n_val))
    final.booster_.save_model(str(MODELS / "reranker_v2.txt"))
    imp = pd.DataFrame({"feature": FEATURES, "gain": final.booster_.feature_importance(importance_type="gain")})
    imp["share"] = (imp["gain"] / imp["gain"].sum()).round(3)
    print("\nfeature importance (gain share):")
    print(imp.sort_values("gain", ascending=False)[["feature", "share"]].to_string(index=False))

    old = lgb.Booster(model_file=str(MODELS / "reranker.txt"))
    n_rel = test["n_rel"]
    results = {
        "frozen clip": metrics_for(test["flags_base"], n_rel),
        "+ projection heads": metrics_for(test["y"], n_rel),
        "+ old reranker (serve-time feats)": metrics_for(rank_flags(old, test["X_old"], test["y"], 8), n_rel),
        "+ reranker v2": metrics_for(rank_flags(final.booster_, test["X"], test["y"], len(FEATURES)), n_rel),
    }
    cols = ["recall@1", "recall@5", "recall@10", "recall@20", "precision@10", "ndcg@10", "map@10"]
    df = pd.DataFrame({name: {c: round(v[c], 4) for c in cols} for name, v in results.items()}).T
    print(f"\ntest results (gallery = {int(((D['split'] == 'test') & D['valid']).sum())} test images, {len(n_rel)} queries):")
    print(df.to_string())
    base_r10 = results["frozen clip"]["recall@10"]
    print(f"\nrecall@10 lift vs frozen clip: heads x{results['+ projection heads']['recall@10'] / base_r10:.2f}, "
          f"v2 x{results['+ reranker v2']['recall@10'] / base_r10:.2f}")
    (CACHE / "v2_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
