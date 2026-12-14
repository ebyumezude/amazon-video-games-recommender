"""Run from the repository root after sh download.sh."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from engine import metrics, score, rank

OUT = Path("model")
CUTOFF = 1577836800000  # 2020-01-01 UTC in milliseconds


def catalog():
    with gzip.open("data/meta.gz", "rt") as source:
        for line in source:
            d = json.loads(line)
            cats = d["categories"]
            if cats and cats[-1] == "Games" and len(cats) >= 3 and d["title"]:
                text = " ".join([d["title"]] * 3 + cats + d["description"] + d["features"])
                yield d["parent_asin"], d["title"], cats[-2], text


def matrix(df, users, items):
    subset = df[df.user_id.isin(users) & df.parent_asin.isin(items)]
    coords = users.get_indexer(subset.user_id), items.get_indexer(subset.parent_asin)
    x = csr_matrix((np.ones(len(subset), dtype="f"), coords), (len(users), len(items)))
    x.data[:] = 1
    return x


def evaluate(x, seen, future, model):
    # Compare identical candidate sets, excluding every previous review.
    future = future - future.multiply(seen)
    future.eliminate_zeros()
    eligible = np.flatnonzero((x.getnnz(1) >= 2) & (future.getnnz(1) > 0))
    cohort = np.random.default_rng(42).permutation(eligible)[:2000]
    neighbors = normalize(x)
    results = []
    for start in range(0, len(cohort), 64):
        ids = cohort[start:start+64]
        scores = score(x[ids], model)
        scores["Popularity"] = np.broadcast_to(np.asarray(x.sum(0)), scores["Item"].shape)
        similarity = (neighbors[ids] @ neighbors.T).toarray()
        similarity[np.arange(len(ids)), ids] = 0
        top = np.argpartition(similarity, -50, axis=1)[:, -50:]
        weights = np.take_along_axis(similarity, top, axis=1)
        w = csr_matrix((weights.ravel(), top.ravel(), np.arange(len(ids)+1)*50),
                       shape=similarity.shape)
        scores["User"] = (w @ x).toarray()
        for i, uid in enumerate(ids):
            mask = seen[uid].toarray()[0].astype(bool)
            target = future[uid].toarray()[0].astype(bool)
            for name, values in scores.items():
                results.append([name, *metrics(rank(values[i], mask), target)])
    table = pd.DataFrame(results, columns=["Model", "Precision@10", "Recall@10", "NDCG@10"])
    table = table.groupby("Model").mean().sort_values("NDCG@10", ascending=False)
    print(len(cohort), table)
    table.to_csv(OUT / "metrics.csv", float_format="%.6f")
    return len(cohort)


def main():
    raw = pd.read_csv("data/ratings.gz")
    games = pd.DataFrame(catalog(), columns=["asin", "title", "platform", "text"])
    games = games.drop_duplicates("asin").set_index("asin")
    reviews = raw[raw.parent_asin.isin(games.index)].sort_values("timestamp")
    before = reviews[reviews.timestamp < CUTOFF]
    positive = before[before.rating >= 4]
    items = positive.parent_asin.value_counts().head(1200).index
    games = games.loc[items].copy()
    users = pd.Index(positive.loc[positive.parent_asin.isin(items), "user_id"].unique())
    x = matrix(positive, users, items)
    games["likes"] = np.asarray(x.sum(0)).ravel().astype(int)
    print(len(raw), len(reviews), x.shape, x.nnz, flush=True)
    tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True, dtype=np.float32)
    words = tfidf.fit_transform(games.pop("text"))
    collab = normalize(x.T)
    factors = TruncatedSVD(64, random_state=42).fit_transform(collab)
    factors = normalize(factors)
    model = {"Item": (collab @ collab.T).toarray(), "Text": (words @ words.T).toarray(),
             "SVD": factors @ factors.T}
    for values in model.values():
        np.fill_diagonal(values, 0)
    np.savez_compressed(OUT / "scores.npz", **model)
    games.to_csv(OUT / "games.csv", index_label="asin")
    later = reviews[(reviews.timestamp >= CUTOFF) & (reviews.rating >= 4)]
    size = evaluate(x, matrix(before, users, items), matrix(later, users, items), model)
    stats = dict(raw=len(raw), games_reviews=len(reviews), users=len(users), likes=x.nnz,
                 evaluated=size, ratings=reviews.rating.astype(int).value_counts().sort_index().tolist())
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
