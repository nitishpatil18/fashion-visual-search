"""short-query eval + reranker training. NO torch imports.
queries: short_queries.csv (user-style text). relevant = gallery items matching
every attribute the query states. gallery = one split (val for training, test for eval).
run from ml-service/ with the venv active."""

import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from tqdm import tqdm
from rerank_v2 import load, build, metrics_for, rank_flags, TOP, KS, FEATURES, SEED, CACHE, MODELS


def build_short(D, Q, raw, proj, split_name):
    g = np.where((D["split"] == split_name) & D["valid"])[0]
    parts = pd.Series(D["key"][g]).str.split("|", expand=True).to_numpy()
    gart, gcol, ggen = parts[:, 0], parts[:, 1], parts[:, 2]
    gi_p, gi_b = D["img_p"][g], D["img_emb"][g]
    K = max(KS)
    cache = {}
    out = {k: [] for k in ["X", "X_old", "y", "n_rel", "flags_base", "cat"]}
    sub = Q[Q["split"] == split_name]
    for ridx, r in tqdm(sub.iterrows(), total=len(sub), desc=f"short {split_name}"):
        ck = (r["art"], r["col"], r["gen"])
        if ck not in cache:
            mk = (gart == r["art"])
            if r["col"]:
                mk = mk & (gcol == r["col"])
            if r["gen"]:
                mk = mk & (ggen == r["gen"])
            cache[ck] = mk
        mask = cache[ck]
        n_rel = int(mask.sum())
        if n_rel < 1:
            continue
        sp = gi_p @ proj[ridx]
        sb = gi_b @ raw[ridx]
        top = np.argpartition(-sp, TOP)[:TOP]
        top = top[np.argsort(-sp[top])]
        topb = np.argpartition(-sb, K)[:K]
        topb = topb[np.argsort(-sb[topb])]

        qt = set(str(r["text"]).lower().split())
        jac = np.zeros(TOP, dtype=np.float32)
        cov = np.zeros(TOP, dtype=np.float32)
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
        out["y"].append(mask[top].astype(np.int32))
        out["n_rel"].append(n_rel)
        out["flags_base"].append(mask[topb].astype(np.int32))
        out["cat"].append((1 if r["col"] else 0) + (2 if r["gen"] else 0))
    return out


def fit(Xs, ys):
    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    r = lgb.LGBMRanker(
        objective="lambdarank", n_estimators=200, learning_rate=0.05,
        num_leaves=31, min_child_samples=50, subsample=0.9, subsample_freq=1,
        colsample_bytree=0.9, random_state=SEED, n_jobs=4, verbose=-1,
    )
    r.fit(X, y, group=[TOP] * len(Xs))
    return r.booster_


def ndcg10(flags, n_rel):
    f = flags[:10]
    dcg = float((f / np.log2(np.arange(len(f)) + 2)).sum())
    idcg = float((1.0 / np.log2(np.arange(min(n_rel, 10)) + 2)).sum())
    return dcg / idcg


def table(results, cols):
    return pd.DataFrame({n: {c: round(v[c], 4) for c in cols} for n, v in results.items()}).T


def main():
    D = load()
    Q = pd.read_csv(CACHE / "short_queries.csv")
    Q["col"] = Q["col"].fillna("").astype(str)
    Q["gen"] = Q["gen"].fillna("").astype(str)
    raw = np.load(CACHE / "short_txt_emb.npy")
    proj = np.load(CACHE / "short_txt_proj.npy")
    assert len(raw) == len(Q) == len(proj)

    s_val = build_short(D, Q, raw, proj, "val")
    s_test = build_short(D, Q, raw, proj, "test")
    f_val = build(D, "val")
    f_test = build(D, "test")
    print(f"short queries: val {len(s_val['y'])}, test {len(s_test['y'])}")

    full_b = fit(f_val["X"], f_val["y"])
    short_b = fit(s_val["X"], s_val["y"])
    mixed_b = fit(f_val["X"] + s_val["X"], f_val["y"] + s_val["y"])
    short_b.save_model(str(MODELS / "reranker_v2_short.txt"))
    mixed_b.save_model(str(MODELS / "reranker_v2_mixed.txt"))
    imp = pd.DataFrame({"feature": FEATURES, "gain": mixed_b.feature_importance(importance_type="gain")})
    imp["share"] = (imp["gain"] / imp["gain"].sum()).round(3)
    print("\nmixed model feature importance:")
    print(imp.sort_values("gain", ascending=False)[["feature", "share"]].to_string(index=False))

    old = lgb.Booster(model_file=str(MODELS / "reranker.txt"))
    n = len(FEATURES)

    # ---- short-query test ----
    nr = s_test["n_rel"]
    ranked = {
        "frozen clip": s_test["flags_base"],
        "+ projection heads": s_test["y"],
        "+ old reranker (serve-time feats)": rank_flags(old, s_test["X_old"], s_test["y"], 8),
        "+ v2 trained on full captions": rank_flags(full_b, s_test["X"], s_test["y"], n),
        "+ v2 trained on short queries": rank_flags(short_b, s_test["X"], s_test["y"], n),
        "+ v2 mixed (full + short)": rank_flags(mixed_b, s_test["X"], s_test["y"], n),
    }
    res_s = {k: metrics_for(v, nr) for k, v in ranked.items()}
    cols = ["precision@1", "precision@5", "precision@10", "ndcg@10", "map@10"]
    print(f"\nSHORT-QUERY test ({len(nr)} queries, gallery = test images):")
    print(table(res_s, cols).to_string())

    cats = np.array(s_test["cat"])
    names = {0: "type only", 1: "type+colour", 2: "type+gender", 3: "type+colour+gender"}
    rows = {}
    for c, nm in names.items():
        idx = np.where(cats == c)[0]
        rows[f"{nm} (n={len(idx)})"] = {
            m: round(float(np.mean([ndcg10(ranked[m][i], nr[i]) for i in idx])), 4)
            for m in ["frozen clip", "+ projection heads", "+ v2 mixed (full + short)"]
        }
    print("\nndcg@10 by what the query states:")
    print(pd.DataFrame(rows).T.to_string())

    # ---- full-caption test, does the mixed model hold up? ----
    nrf = f_test["n_rel"]
    ranked_f = {
        "frozen clip": f_test["flags_base"],
        "+ projection heads": f_test["y"],
        "+ v2 trained on full captions": rank_flags(full_b, f_test["X"], f_test["y"], n),
        "+ v2 mixed (full + short)": rank_flags(mixed_b, f_test["X"], f_test["y"], n),
    }
    res_f = {k: metrics_for(v, nrf) for k, v in ranked_f.items()}
    print(f"\nFULL-CAPTION test ({len(nrf)} queries):")
    print(table(res_f, ["recall@10", "precision@10", "ndcg@10", "map@10"]).to_string())

    (CACHE / "v2_short_metrics.json").write_text(json.dumps({"short": res_s, "full": res_f}, indent=2))


if __name__ == "__main__":
    main()
