#!/usr/bin/env python3
"""Aggregate raw benchmark CSVs into median, IQR, speedup, efficiency, and Karp-Flatt metrics."""

from __future__ import annotations

import argparse
import glob
import os
import sys
import numpy as np
import pandas as pd


def summarize_series(s: pd.Series) -> dict[str, float]:
    med = float(s.median())
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    iqr_pct = (iqr / med * 100.0) if med > 0 else 0.0
    return {
        "median": med,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "iqr_pct": iqr_pct,
        "min": float(s.min()),
        "max": float(s.max()),
        "mean": float(s.mean()),
        "std": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
    }


def analyze_a1(files: list[str], out_path: str) -> None:
    dfs = [pd.read_csv(p) for p in files]
    df = pd.concat(dfs, ignore_index=True)

    group_cols = ["exp", "impl", "variant", "N", "pattern", "repeat_kernel", "p"]
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        rec = dict(zip(group_cols, keys))
        rec["n_reps"] = int(len(g))
        for col in ["t_init", "t_compute", "t_comm", "t_total"]:
            stats = summarize_series(g[col])
            for k_stat, v_stat in stats.items():
                rec[f"{col}_{k_stat}"] = v_stat
        rec["bandwidth_gbs"] = (
            (16.0 * rec["N"]) / (rec["t_compute_median"] * 1e9)
            if rec["t_compute_median"] > 0
            else np.nan
        )
        rec["gflops"] = (
            (2.0 * rec["N"]) / (rec["t_compute_median"] * 1e9)
            if rec["t_compute_median"] > 0
            else np.nan
        )
        rows.append(rec)

    res = pd.DataFrame(rows)
    # Match baseline dot_seq (same exp, N, pattern)
    seq_base = res[res["impl"] == "dot_seq"].set_index(["exp", "N", "pattern"])["t_compute_median"].to_dict()
    seq_tot = res[res["impl"] == "dot_seq"].set_index(["exp", "N", "pattern"])["t_total_median"].to_dict()

    speedups = []
    effs = []
    karp_flatts = []
    speedups_tot = []
    for _, r in res.iterrows():
        t1 = seq_base.get((r["exp"], r["N"], r["pattern"]), np.nan)
        t1_tot = seq_tot.get((r["exp"], r["N"], r["pattern"]), np.nan)
        p = int(r["p"])
        s = t1 / r["t_compute_median"] if pd.notna(t1) and r["t_compute_median"] > 0 else np.nan
        s_tot = t1_tot / r["t_total_median"] if pd.notna(t1_tot) and r["t_total_median"] > 0 else np.nan
        e = s / p if pd.notna(s) else np.nan
        kf = ((1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)) if (pd.notna(s) and s > 0 and p > 1) else np.nan
        speedups.append(s)
        speedups_tot.append(s_tot)
        effs.append(e)
        karp_flatts.append(kf)

    res["speedup"] = speedups
    res["speedup_total"] = speedups_tot
    res["efficiency"] = effs
    res["karp_flatt"] = karp_flatts

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    res.to_csv(out_path, index=False)
    print(f"[analyze] Wrote A1 summary ({len(res)} rows) -> {out_path}")

    noisy = res[res["t_compute_iqr_pct"] > 10.0]
    for _, r in noisy.iterrows():
        print(
            f"[WARN noisy A1] exp={r['exp']} {r['impl']}({r['variant']}) N={r['N']} p={r['p']}: "
            f"IQR={r['t_compute_iqr_pct']:.1f}% of median"
        )


def analyze_kmeans(files: list[str], out_path: str) -> None:
    dfs = [pd.read_csv(p) for p in files]
    df = pd.concat(dfs, ignore_index=True)
    df["t_compute"] = df["t_assign"] + df["t_update"] + df["t_comm"]
    df["t_kernel"] = df["t_assign"] + df["t_update"]

    group_cols = ["exp", "impl", "variant", "N", "D", "K", "dist", "init", "fuse", "p"]
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        rec = dict(zip(group_cols, keys))
        rec["n_reps"] = int(len(g))
        iters_stats = summarize_series(g["iters"])
        rec["iters_median"] = iters_stats["median"]
        rec["iters_q1"] = iters_stats["q1"]
        rec["iters_q3"] = iters_stats["q3"]
        rec["iters_iqr"] = iters_stats["iqr"]
        rec["sse_median"] = float(g["sse"].median())
        rec["sse_iqr"] = float(g["sse"].quantile(0.75) - g["sse"].quantile(0.25))
        if "ari" in g.columns and g["ari"].notna().any():
            ari_vals = pd.to_numeric(g["ari"], errors="coerce").dropna()
            rec["ari_median"] = float(ari_vals.median()) if len(ari_vals) else np.nan
            rec["ari_iqr"] = float(ari_vals.quantile(0.75) - ari_vals.quantile(0.25)) if len(ari_vals) else np.nan
        else:
            rec["ari_median"] = np.nan
            rec["ari_iqr"] = np.nan

        for col in ["t_io", "t_init", "t_assign", "t_update", "t_comm", "t_kernel", "t_compute", "t_total"]:
            stats = summarize_series(g[col])
            for k_stat, v_stat in stats.items():
                rec[f"{col}_{k_stat}"] = v_stat

        t_comp = rec["t_compute_median"]
        iters = rec["iters_median"]
        rec["time_per_iter_ms"] = (t_comp / iters * 1000.0) if iters > 0 else np.nan
        rec["points_per_sec_iter"] = (rec["N"] * iters / t_comp) if t_comp > 0 else np.nan
        rec["gflops"] = (
            (3.0 * rec["N"] * rec["K"] * rec["D"] * iters) / (t_comp * 1e9)
            if t_comp > 0
            else np.nan
        )
        rows.append(rec)

    res = pd.DataFrame(rows)
    # Baseline T1 from seq matching (exp, N, D, K, dist, init, fuse)
    seq_rows = res[res["impl"] == "seq"]
    seq_comp = seq_rows.set_index(["exp", "N", "D", "K", "dist", "init", "fuse"])["t_compute_median"].to_dict()
    seq_tot = seq_rows.set_index(["exp", "N", "D", "K", "dist", "init", "fuse"])["t_total_median"].to_dict()

    speedups, speedups_tot, effs, kfs = [], [], [], []
    for _, r in res.iterrows():
        key = (r["exp"], r["N"], r["D"], r["K"], r["dist"], r["init"], r["fuse"])
        t1 = seq_comp.get(key, np.nan)
        t1_tot = seq_tot.get(key, np.nan)
        p = int(r["p"])
        s = t1 / r["t_compute_median"] if pd.notna(t1) and r["t_compute_median"] > 0 else np.nan
        s_tot = t1_tot / r["t_total_median"] if pd.notna(t1_tot) and r["t_total_median"] > 0 else np.nan
        e = s / p if pd.notna(s) else np.nan
        kf = ((1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)) if (pd.notna(s) and s > 0 and p > 1) else np.nan
        speedups.append(s)
        speedups_tot.append(s_tot)
        effs.append(e)
        kfs.append(kf)

    res["speedup"] = speedups
    res["speedup_total"] = speedups_tot
    res["efficiency"] = effs
    res["karp_flatt"] = kfs

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    res.to_csv(out_path, index=False)
    print(f"[analyze] Wrote K-means summary ({len(res)} rows) -> {out_path}")

    noisy = res[res["t_compute_iqr_pct"] > 10.0]
    for _, r in noisy.iterrows():
        print(
            f"[WARN noisy KMeans] exp={r['exp']} {r['impl']}({r['variant']}) "
            f"N={r['N']} D={r['D']} K={r['K']} p={r['p']}: IQR={r['t_compute_iqr_pct']:.1f}% of median"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze raw TTSS benchmark CSVs.")
    p.add_argument("--input", default="results/raw", help="Raw CSV directory")
    p.add_argument("--out", default="results/summary.csv", help="K-means summary CSV path")
    p.add_argument("--a1-out", default="results/a1_summary.csv", help="A1 summary CSV path")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    all_csv = sorted(glob.glob(os.path.join(args.input, "*.csv")))
    if not all_csv:
        print(f"No CSV files found in {args.input}", file=sys.stderr)
        return 1

    a1_files = [p for p in all_csv if os.path.basename(p).startswith("a1")]
    km_files = [p for p in all_csv if not os.path.basename(p).startswith("a1")]

    if a1_files:
        analyze_a1(a1_files, args.a1_out)
    if km_files:
        analyze_kmeans(km_files, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
