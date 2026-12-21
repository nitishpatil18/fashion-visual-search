# fashion visual search

multi-modal search over 44k fashion products. clip embeddings + trained projection heads + learned reranker. supports text-to-image and image-to-image queries with about 15-25 ms server-side latency per text query once warm (apple m-series, mps; the first request after startup takes about 300 ms).

built end-to-end: data pipeline, contrastive training, two-stage retrieval, lightgbm learning-to-rank, fastapi service, react ui.

## results

**evaluation protocol.** the gallery is the test split only: 4,410 images that neither the projection heads nor the reranker trained on. a query's relevant items are the gallery items sharing the attributes it states. relevance is a catalog-attribute proxy, not human judgment.

**text search, full-caption queries** (3,878 queries, avg 22.8 relevant items each)

| metric | frozen clip | + projection heads | + reranker |
|--------|------------:|-------------------:|-----------:|
| recall@10    | 0.316 | 0.457 | 0.552 |
| precision@10 | 0.354 | 0.524 | 0.605 |
| ndcg@10      | 0.453 | 0.679 | 0.816 |
| map@10       | 0.323 | 0.566 | 0.731 |

**text search, short typed queries** (4,410 queries like "navy blue shirts men", "women heels"; each states a random subset of type, colour and gender)

| metric | frozen clip | + projection heads | + reranker |
|--------|------------:|-------------------:|-----------:|
| precision@1  | 0.566 | 0.689 | 0.981 |
| precision@10 | 0.475 | 0.559 | 0.758 |
| ndcg@10      | 0.563 | 0.673 | 0.966 |
| map@10       | 0.452 | 0.564 | 0.952 |

**image search, image to image** (3,878 queries, projected similarity only, no reranker)

| metric | frozen clip | + projection heads |
|--------|------------:|-------------------:|
| recall@10    | 0.183 | 0.304 |
| precision@10 | 0.210 | 0.353 |
| ndcg@10      | 0.277 | 0.451 |
| map@10       | 0.175 | 0.337 |

**how to read these**
- the projection heads lift recall@10 by **1.45x** for text and **1.66x** for image search over frozen clip. these are the cleanest numbers.
- the reranker lifts ndcg@10 from 0.68 to 0.82 on full-caption queries and from 0.67 to 0.97 on short queries.
- the reranker's biggest feature is query-token coverage of the product caption, so it behaves as a learned dense + lexical hybrid. relevance labels come from the same catalog attributes that appear in captions, so the short-query reranker numbers overstate real-world gains. treat them as "works well on attribute-style queries".
- the reranker is text-only. image queries use projected similarity.
- an earlier version of this readme reported 3.2x recall@10. that number came from reranker features that were the relevance definition itself, and from a gallery larger than the labelled set. both are fixed here (`src/eval_serve_parity.py` reproduces the old leakage).

## architecture

```text
text query / image
        |
        v
clip vit-b/32 (frozen)
        |  raw 512-dim embedding
        v
trained projection head (mlp + residual + layernorm)
        |  projected 512-dim embedding (l2 normalized)
        v
faiss flat ip index
        |  top-100 candidates
        v
lightgbm ranker (text queries only)
        |  rerank by 6 serve-time features
        v
top-k results
```

**stage 1 retrieval (faiss).** projected clip vectors indexed with `IndexFlatIP`. inner product on l2-normalized vectors equals cosine similarity. retrieves top-100 candidates in ~1ms.

**stage 2 rerank (lightgbm).** lambdarank over the top-100 candidates, text queries only. features: projected similarity, raw clip similarity, gap to the top candidate, token jaccard and query-token coverage against the product caption, and dense rank. every feature exists at query time. image queries skip this stage.

## training

**projection heads.** two-layer mlp (512 → 1024 → 512) with gelu, dropout 0.1, residual connection, layernorm. trained with infonce contrastive loss + mined hard negatives.

about 200k (anchor, positive, hard_negative) triplets (199,709 after filtering) mined from the train split:
- **positive**: another product sharing (articleType, baseColour, gender) with anchor
- **hard negative**: same articleType, different baseColour, picked from clip's top-50 nearest neighbors (visually confusable items)

15 epochs max, early stopping on val recall@10, best epoch 6. 5 seconds per epoch on m5 mps with 195k training pairs at batch 512.

**lightgbm reranker (v2).** trained on the val split only: 3,865 full-caption queries and 4,404 short queries, 100 candidates each, gallery = val images, so it never sees test images or the images the heads trained on. objective lambdarank, 200 trees, learning rate 0.05, num_leaves 31. the same model is served for text queries.

feature importance (gain share):

| feature | share |
|---------|------:|
| coverage | 0.510 |
| rank | 0.209 |
| jaccard | 0.154 |
| proj_gap | 0.084 |
| proj_sim | 0.039 |
| base_sim | 0.005 |

the v1 reranker also used article, colour and gender match features, which are the relevance definition. it looked better offline and could not work at serve time, so v2 drops them.

## stack

- **ml service**: python 3.11, pytorch (mps + cpu), transformers, faiss-cpu, lightgbm, fastapi, uvicorn
- **backend**: node 22, express, multer, axios
- **frontend**: react 19, vite 8, tailwind 4
- **data**: kaggle fashion product images dataset (44,419 products with metadata)

## dataset

paramaggarwal/fashion-product-images-dataset. 44,441 product images in the download. 7 master categories (apparel, accessories, footwear, ...), 47 subcategories, 142 article types, 46 colors. structured metadata: gender, season, usage, productDisplayName.

**preprocessing**: `src/prepare_metadata.py` reads `styles.csv` (44,424 parseable rows), drops the 5 whose image file is missing from the download, and adds an `img_path` column, leaving 44,419 products. captions built by concatenating `productDisplayName + baseColour + articleType + gender + usage + season`.

**splits**: 80/10/10 stratified by articleType. evaluation queries: test products with at least 2 relevant items in the test split (3,878 queries).

## run locally

requires python 3.11+, node 22+, ~15gb disk for the dataset, ~3gb ram for the ml service.

```bash
git clone https://github.com/nitishpatil18/fashion-visual-search
cd fashion-visual-search

# ml service setup
cd ml-service
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# download dataset (requires kaggle api token in ~/.kaggle/kaggle.json)
mkdir -p data/raw
kaggle datasets download -d paramaggarwal/fashion-product-images-dataset -p data/raw
unzip data/raw/fashion-product-images-dataset.zip -d data/raw
rm data/raw/fashion-product-images-dataset.zip

# run the full pipeline
python src/prepare_metadata.py      # clean styles.csv -> metadata_clean.csv (drops 5 rows)
python src/embeddings.py            # ~10 min on m5 mps
python src/text_embeddings.py       # ~1 min
python src/split.py                 # instant
python src/eval_metrics.py          # baseline numbers
python src/pair_mining.py           # ~4 min
python src/train.py                 # ~2 min, 15 epochs
python src/eval_trained.py          # trained heads numbers
python src/project_embeddings.py    # cache projected vectors
python src/make_short_queries.py    # short user-style queries
python src/encode_short_queries.py  # clip + trained text head, seconds on mps
python src/rerank_v2.py             # clean-protocol eval + reranker v2
python src/rerank_v2_short.py       # short-query eval, writes the served reranker_v2_mixed.txt
python src/build_faiss_index.py     # build serving index

# install backend + frontend
cd ../backend && npm install
cd ../frontend && npm install
cd ..
npm install

# run all 3 services
npm run dev
```

open http://localhost:5173.

## project structure

```text
fashion-visual-search/
├── ml-service/
│   ├── src/
│   │   ├── prepare_metadata.py     # clean styles.csv, drop rows with no image
│   │   ├── embeddings.py           # clip image embeddings
│   │   ├── text_embeddings.py      # clip text embeddings
│   │   ├── split.py                # train/val/test, eval set
│   │   ├── eval_metrics.py         # baseline retrieval
│   │   ├── pair_mining.py          # hard negative triplets
│   │   ├── train.py                # contrastive training
│   │   ├── eval_trained.py         # trained projection heads eval
│   │   ├── project_embeddings.py   # cache projected vectors
│   │   ├── build_rerank_data.py    # generate reranker training data (v1, superseded)
│   │   ├── train_reranker.py       # lightgbm lambdarank (v1, superseded)
│   │   ├── eval_reranker.py        # full pipeline eval (v1, superseded)
│   │   ├── rerank_v2.py            # clean-protocol eval + reranker v2
│   │   ├── rerank_v2_short.py      # short-query eval, trains served reranker
│   │   ├── make_short_queries.py   # user-style query generator
│   │   ├── encode_short_queries.py # clip + head encoding of those queries
│   │   ├── eval_serve_parity.py    # reproduces the v1 leakage
│   │   ├── build_faiss_index.py    # serving index
│   │   └── api.py                  # fastapi service
│   ├── models/                     # trained artifacts (gitignored)
│   ├── data/                       # raw + cached embeddings (gitignored)
│   └── requirements.txt
├── backend/
│   └── src/server.js               # express proxy + image serving
├── frontend/
│   └── src/App.jsx                 # react + tailwind ui
└── package.json                    # npm run dev (concurrently)
```

## engineering notes

a few non-obvious problems hit during development:

- **clip foundation model.** the actual clip vit-b/32 weights are frozen. only the projection heads are trained. trying to train clip from scratch on a macbook is unrealistic. this is also how production retrieval systems typically work: freeze the foundation model, train cheap heads.

- **mps + libomp conflicts.** pytorch (mps), lightgbm, and faiss each ship their own openmp runtime. loading them in the same fastapi process triggered segfaults and deadlocks. fixed by (1) importing lightgbm before torch, (2) `torch.set_num_threads(1)`, (3) using a permanent cpu clip model for image encoding (mps vision_model hangs after lightgbm is loaded).

- **reranker leakage.** the first reranker used article, colour and gender match features, which are the relevance definition, and was evaluated over a gallery 10x larger than its labelled set. fixing the protocol (test-only gallery, reranker trained on val) and restricting features to what exists at query time cut the headline recall@10 lift from 3.2x to 1.45x for the heads alone and 1.75x with the reranker.

- **rerank latency.** initial implementation called `faiss.reconstruct()` 100 times per query inside a loop. vectorizing the candidate feature extraction took latency from 1133ms to 95ms (12x).
