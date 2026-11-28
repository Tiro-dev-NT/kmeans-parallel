#!/usr/bin/env python3
"""Generate synthetic uniform or skewed Gaussian blob datasets in binary format.

Binary dataset layout (.bin):
  - int64_t N (little-endian, 8 bytes)
  - int32_t D (little-endian, 4 bytes)
  - N * D float64 coordinates in row-major C order

Binary labels layout (.labels):
  - N int32_t cluster labels (little-endian)

Optional initial centroids layout (.init.bin):
  - int32_t K (little-endian, 4 bytes)
  - int32_t D (little-endian, 4 bytes)
  - K * D float64 centroid coordinates in row-major order
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import numpy as np


def read_dataset(path: str) -> tuple[int, int, np.ndarray]:
    with open(path, "rb") as f:
        header = f.read(12)
        if len(header) != 12:
            raise ValueError(f"Invalid .bin header in {path}")
        n, d = struct.unpack("<qi", header)
        x = np.fromfile(f, dtype="<f8", count=n * d)
    if x.size != n * d:
        raise ValueError(f"Expected {n * d} doubles in {path}, got {x.size}")
    return n, d, x.reshape((n, d))


def write_init_bin(path: str, centroids: np.ndarray) -> None:
    k, d = centroids.shape
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", int(k), int(d)))
        np.ascontiguousarray(centroids, dtype="<f8").tofile(f)


def generate_centers(
    rng: np.random.Generator,
    k: int,
    d: int,
    center_box: float,
    cluster_std: float,
) -> np.ndarray:
    """Place K well-separated centers via adaptive rejection sampling."""
    if k == 1:
        return rng.uniform(-center_box, center_box, size=(1, d)).astype(np.float64)

    target_sep = max(6.0 * cluster_std, 3.5 * cluster_std * math.sqrt(d))
    box = float(center_box)
    if d == 1 and k * target_sep > 1.5 * box:
        box = max(box, k * target_sep)

    centers = np.empty((k, d), dtype=np.float64)
    centers[0] = rng.uniform(-box, box, size=d)

    min_sep = target_sep
    for idx in range(1, k):
        placed = False
        for attempt in range(400):
            if attempt == 200:
                min_sep *= 0.6
            cand = rng.uniform(-box, box, size=d)
            dists = np.linalg.norm(centers[:idx] - cand, axis=1)
            if np.all(dists >= min_sep):
                centers[idx] = cand
                placed = True
                break
        if not placed:
            # Fallback: widen box for remaining center
            box *= 1.5
            centers[idx] = rng.uniform(-box, box, size=d)
    return centers


def compute_counts(n: int, k: int, dist: str, skew_ratio: float) -> np.ndarray:
    if k == 1:
        return np.array([n], dtype=np.int64)
    if dist == "uniform":
        base = n // k
        rem = n % k
        counts = np.full(k, base, dtype=np.int64)
        counts[:rem] += 1
        return counts
    if dist == "skewed":
        c0 = max(1, min(n - (k - 1), int(round(skew_ratio * n)))) if n >= k else n
        rem_total = n - c0
        base = rem_total // (k - 1)
        rem = rem_total % (k - 1)
        counts = np.empty(k, dtype=np.int64)
        counts[0] = c0
        counts[1:] = base
        if rem > 0:
            counts[1 : 1 + rem] += 1
        return counts
    raise ValueError(f"Unknown dist: {dist}")


def init_kmeanspp_sample(
    rng: np.random.Generator, x: np.ndarray, k: int
) -> np.ndarray:
    n, d = x.shape
    centroids = np.empty((k, d), dtype=np.float64)
    first = int(rng.integers(0, n))
    centroids[0] = x[first]
    min_sq = np.sum((x - centroids[0]) ** 2, axis=1)
    for c in range(1, k):
        total = float(np.sum(min_sq))
        if total <= 0.0:
            idx = int(rng.integers(0, n))
        else:
            probs = min_sq / total
            idx = int(rng.choice(n, p=probs))
        centroids[c] = x[idx]
        if c + 1 < k:
            sq = np.sum((x - centroids[c]) ** 2, axis=1)
            np.minimum(min_sq, sq, out=min_sq)
    return centroids


def generate_dataset(args: argparse.Namespace) -> None:
    if args.n <= 0 or args.d <= 0 or args.k <= 0:
        raise ValueError("n, d, and k must be positive integers")

    rng = np.random.default_rng(args.seed)
    centers = generate_centers(
        rng, args.k, args.d, args.center_box, args.cluster_std
    )
    counts = compute_counts(args.n, args.k, args.dist, args.skew_ratio)

    labels = np.repeat(np.arange(args.k, dtype=np.int32), counts)
    rng.shuffle(labels)

    bin_path = f"{args.out_prefix}.bin"
    labels_path = f"{args.out_prefix}.labels"
    os.makedirs(os.path.dirname(bin_path) or ".", exist_ok=True)

    with open(labels_path, "wb") as fl:
        labels.astype("<i4").tofile(fl)

    chunk_size = max(1, int(args.chunk_size))
    init_sample_parts = []
    sample_cap = min(args.n, max(args.k * 200, 50000))

    with open(bin_path, "wb") as fb:
        fb.write(struct.pack("<qi", int(args.n), int(args.d)))
        for start in range(0, args.n, chunk_size):
            end = min(args.n, start + chunk_size)
            cl = labels[start:end]
            noise = rng.normal(
                0.0, args.cluster_std, size=(end - start, args.d)
            )
            chunk = centers[cl] + noise
            np.ascontiguousarray(chunk, dtype="<f8").tofile(fb)
            if args.init_out and start < sample_cap:
                need = sample_cap - start
                init_sample_parts.append(chunk[:need])

    if args.init_out:
        init_rng = np.random.default_rng(args.init_seed)
        sample_x = np.vstack(init_sample_parts)
        if args.init_method == "random":
            chosen = init_rng.choice(sample_x.shape[0], size=args.k, replace=False)
            centroids = sample_x[chosen]
        else:
            centroids = init_kmeanspp_sample(init_rng, sample_x, args.k)
        write_init_bin(args.init_out, centroids)


def build_init_from_existing(args: argparse.Namespace) -> None:
    n, d, x = read_dataset(args.init_from_bin)
    if args.k > n:
        raise ValueError(f"k ({args.k}) cannot exceed N ({n})")
    init_rng = np.random.default_rng(args.init_seed)
    if args.init_method == "random":
        chosen = init_rng.choice(n, size=args.k, replace=False)
        centroids = x[chosen]
    else:
        centroids = init_kmeanspp_sample(init_rng, x, args.k)
    write_init_bin(args.init_out, centroids)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate binary K-means datasets.")
    p.add_argument("--n", type=int, default=1000000, help="Number of points")
    p.add_argument("--d", type=int, default=16, help="Number of dimensions")
    p.add_argument("--k", type=int, default=16, help="Number of clusters")
    p.add_argument(
        "--dist",
        choices=["uniform", "skewed"],
        default="uniform",
        help="Cluster size distribution",
    )
    p.add_argument("--seed", type=int, default=42, help="RNG seed")
    p.add_argument("--cluster-std", type=float, default=0.5, help="Gaussian std")
    p.add_argument(
        "--center-box", type=float, default=20.0, help="Half-width of center box"
    )
    p.add_argument(
        "--skew-ratio",
        type=float,
        default=0.8,
        help="Fraction of points in cluster 0 when --dist skewed",
    )
    p.add_argument("--out-prefix", type=str, help="Output prefix (<prefix>.bin/.labels)")
    p.add_argument("--chunk-size", type=int, default=500000, help="Streaming chunk size")
    p.add_argument("--init-out", type=str, default=None, help="Optional .init.bin path")
    p.add_argument(
        "--init-from-bin",
        type=str,
        default=None,
        help="Generate .init.bin from an existing .bin dataset instead of generating data",
    )
    p.add_argument(
        "--init-method",
        choices=["random", "kmeans++"],
        default="kmeans++",
        help="Method when generating --init-out",
    )
    p.add_argument("--init-seed", type=int, default=42, help="Seed for --init-out")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.init_from_bin:
        if not args.init_out:
            print("--init-out is required with --init-from-bin", file=sys.stderr)
            return 1
        build_init_from_existing(args)
        return 0
    if not args.out_prefix:
        print("--out-prefix is required unless --init-from-bin is given", file=sys.stderr)
        return 1
    generate_dataset(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
