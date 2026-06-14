"""Download and preprocess datasets into per-user item sequences.

Output (``data/processed/<name>.pkl``) is a pickled dict::

    {
        "name": str,
        "user_seqs": {user_id: [item_id, ...]},   # ids are contiguous, time-ordered
        "num_users": int,
        "num_items": int,
        "item_pop": np.ndarray,                    # shape (num_items + 1,), counts; index 0 unused
    }

Item ids are remapped to ``1..num_items`` (``0`` is reserved for padding).

Run::

    python -m recsys.data.download --dataset ml-1m
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import requests
from tqdm import tqdm

from recsys.utils import REPO_ROOT

RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

# Amazon's hosting URLs change every few years; override via --url if this 404s.
DATASETS = {
    "ml-1m": {
        "url": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
        "min_user_len": 5,
        "min_item_count": 0,
    },
    "amazon-beauty": {
        "url": "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
        "reviews_Beauty_5.json.gz",
        "min_user_len": 5,
        "min_item_count": 5,
    },
}


def _download(url: str, dest: Path) -> Path:
    """Stream ``url`` to ``dest`` unless it already exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[cache] {dest.name} already downloaded")
        return dest
    print(f"[download] {url}")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as fh, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                fh.write(chunk)
                bar.update(len(chunk))
    return dest


def _read_ml1m(archive: Path) -> list[tuple[str, str, float]]:
    """Read raw (user, item, timestamp) interactions from the ml-1m zip."""
    rows: list[tuple[str, str, float]] = []
    with zipfile.ZipFile(archive) as zf:
        name = next(n for n in zf.namelist() if n.endswith("ratings.dat"))
        with zf.open(name) as fh:
            for line in fh:
                user, item, _rating, ts = line.decode("latin-1").strip().split("::")
                rows.append((user, item, float(ts)))
    return rows


def _read_amazon(archive: Path) -> list[tuple[str, str, float]]:
    """Read raw interactions from an Amazon gzipped json-lines review file."""
    rows: list[tuple[str, str, float]] = []
    with gzip.open(archive, "rt") as fh:
        for line in fh:
            obj = json.loads(line)
            rows.append((obj["reviewerID"], obj["asin"], float(obj["unixReviewTime"])))
    return rows


def preprocess(
    rows: list[tuple[str, str, float]],
    name: str,
    min_user_len: int,
    min_item_count: int,
) -> dict:
    """Turn raw interactions into contiguous, time-ordered per-user sequences.

    Applies a one-pass item-count filter followed by a user-length filter (the
    standard k-core-ish filtering used by SASRec/Bert4Rec papers), then remaps
    raw ids to dense ints with ``0`` reserved for padding.
    """
    if min_item_count > 1:
        item_counts = Counter(item for _u, item, _t in rows)
        rows = [r for r in rows if item_counts[r[1]] >= min_item_count]

    by_user: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for user, item, ts in rows:
        by_user[user].append((ts, item))

    # Drop short users, then build dense id maps deterministically.
    kept_users = sorted(u for u, seq in by_user.items() if len(seq) >= min_user_len)
    user_map = {u: i + 1 for i, u in enumerate(kept_users)}

    raw_items = sorted({item for u in kept_users for _ts, item in by_user[u]})
    item_map = {it: i + 1 for i, it in enumerate(raw_items)}

    user_seqs: dict[int, list[int]] = {}
    item_pop = np.zeros(len(item_map) + 1, dtype=np.int64)
    for u in kept_users:
        seq = [item_map[item] for _ts, item in sorted(by_user[u])]
        user_seqs[user_map[u]] = seq
        for it in seq:
            item_pop[it] += 1

    data = {
        "name": name,
        "user_seqs": user_seqs,
        "num_users": len(user_map),
        "num_items": len(item_map),
        "item_pop": item_pop,
    }
    avg_len = np.mean([len(s) for s in user_seqs.values()])
    print(
        f"[{name}] users={data['num_users']} items={data['num_items']} "
        f"interactions={int(item_pop.sum())} avg_len={avg_len:.1f}"
    )
    return data


def build(dataset: str, url: str | None = None) -> Path:
    """Download (if needed) and preprocess ``dataset``; return the pickle path."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choices: {list(DATASETS)}")
    cfg = DATASETS[dataset]
    url = url or cfg["url"]
    suffix = ".zip" if url.endswith(".zip") else ".json.gz"
    archive = _download(url, RAW_DIR / f"{dataset}{suffix}")

    reader = _read_ml1m if dataset == "ml-1m" else _read_amazon
    rows = reader(archive)
    data = preprocess(rows, dataset, cfg["min_user_len"], cfg["min_item_count"])

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / f"{dataset}.pkl"
    with open(out, "wb") as fh:
        pickle.dump(data, fh)
    print(f"[saved] {out}")
    return out


def load_processed(dataset: str) -> dict:
    """Load a preprocessed dataset, building it on first use."""
    path = PROCESSED_DIR / f"{dataset}.pkl"
    if not path.exists():
        build(dataset)
    with open(path, "rb") as fh:
        return pickle.load(fh)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="ml-1m", choices=list(DATASETS))
    parser.add_argument("--url", default=None, help="override the download URL")
    args = parser.parse_args()
    build(args.dataset, args.url)


if __name__ == "__main__":
    main()
