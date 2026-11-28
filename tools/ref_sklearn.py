#!/usr/bin/env python3
"""Reference K-means runner using scikit-learn (computes SSE, iters, ARI, Silhouette)."""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


def load_bin(path: str) -> tuple[int, int, np.ndarray]:
    with open(path, "rb") as f:
        hdr = f.read(12)
        if len(hdr) != 12:
            raise ValueError(f"Invalid header in {path}")
        n, d = struct.unpack("<qi", hdr)
        x = np.fromfile(f, dtype="<f8", count=n * d)
    if x.size != n * d:
        raise ValueError(f"Truncated dataset in {path}: expected {n * d}, got {x.size}")
    return n, d, x.reshape((n, d))


def load_init_bin(path: str, expected_k: int, expected_d: int) -> np.ndarray:
    with open(path, "rb") as f:
        hdr = f.read(8)
        if len(hdr) != 8:
            raise ValueError(f"Invalid init header in {path}")
        k, d = struct.unpack("<ii", hdr)
        if k != expected_k or d != expected_d:
            raise ValueError(
                f"Init shape mismatch in {path}: got ({k},{d}), expected ({expected_k},{expected_d})"
            )
        c = np.fromfile(f, dtype="<f8", count=k * d)
    if c.size != k * d:
        raise ValueError(f"Truncated init file {path}")
    return c.reshape((k, d))


def load_labels(path: str, expected_n: int) -> np.ndarray:
    lbl = np.fromfile(path, dtype="<i4", count=expected_n)
    if lbl.size != expected_n:
        raise ValueError(f"Expected {expected_n} labels in {path}, got {lbl.size}")
    return lbl


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reference scikit-learn K-means evaluator.")
    p.add_argument("--input", required=True, help="Input .bin dataset path")
    p.add_argument("--k", type=int, required=True, help="Number of clusters")
    p.add_argument("--labels", default=None, help="Optional ground-truth .labels path")
    p.add_argument(
        "--init",
        choices=["random", "kmeans++", "k-means++", "file"],
        default="kmeans++",
        help="Initialization strategy",
    )
    p.add_argument("--init-file", default=None, help="Path to .init.bin when --init file")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--max-iter", type=int, default=20, help="Maximum Lloyd iterations")
    p.add_argument("--tol", type=float, default=0.0, help="Stopping tolerance")
    p.add_argument(
        "--silhouette",
        action="store_true",
        help="Compute Silhouette score on up to 10,000 subsampled points",
    )
    p.add_argument("--labels-out", default=None, help="Optional path to write int32 labels")
    p.add_argument("--out", default=None, help="Optional output JSON path")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()
    n, d, x = load_bin(args.input)
    t_io = time.perf_counter() - t0

    if args.init == "file":
        if not args.init_file:
            print("--init-file is required when --init file", file=sys.stderr)
            return 1
        init_arg = load_init_bin(args.init_file, args.k, d)
    elif args.init in ("kmeans++", "k-means++"):
        init_arg = "k-means++"
    else:
        init_arg = "random"

    km = KMeans(
        n_clusters=args.k,
        init=init_arg,
        n_init=1,
        max_iter=args.max_iter,
        tol=args.tol,
        algorithm="lloyd",
        random_state=args.seed,
    )
    t1 = time.perf_counter()
    pred = km.fit_predict(x).astype(np.int32)
    t_fit = time.perf_counter() - t1

    ari = None
    if args.labels:
        true_labels = load_labels(args.labels, n)
        ari = float(adjusted_rand_score(true_labels, pred))

    sil = None
    if args.silhouette and 1 < args.k < n:
        sample_size = min(n, 10000)
        sil = float(
            silhouette_score(
                x, pred, sample_size=sample_size, random_state=args.seed
            )
        )

    if args.labels_out and args.labels_out != "/dev/null":
        pred.astype("<i4").tofile(args.labels_out)

    record = {
        "impl": "sklearn",
        "N": int(n),
        "D": int(d),
        "K": int(args.k),
        "init": args.init,
        "seed": int(args.seed),
        "max_iter": int(args.max_iter),
        "tol": float(args.tol),
        "iters": int(km.n_iter_),
        "sse": float(km.inertia_),
        "ari": ari,
        "silhouette": sil,
        "t_io": float(t_io),
        "t_fit": float(t_fit),
    }
    line = json.dumps(record)
    if args.out:
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    else:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
