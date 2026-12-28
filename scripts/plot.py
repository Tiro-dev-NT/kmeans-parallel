#!/usr/bin/env python3
"""Generate publication-ready plots with IQR error bars from summary CSVs."""

from __future__ import annotations

import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})


def load_env_subtitle(env_path: str) -> str:
    if not os.path.exists(env_path):
        return ""
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            env = json.load(f)
        cpu = env.get("cpu_model", "")
        cores = env.get("cores_per_socket", "")
        threads = env.get("logical_cpus", "")
        return f"Env: {cpu} ({cores}C/{threads}T)"
    except Exception:
        return ""


def label_series(row: pd.Series) -> str:
    v = str(row.get("variant", "-"))
    impl = str(row["impl"])
    return impl if v in ("-", "nan", "") else f"{impl}-{v}"


def plot_a1(a1_df: pd.DataFrame, out_dir: str, env_note: str) -> None:
    for exp_name, g_exp in a1_df.groupby("exp"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
        seq_map = (
            g_exp[g_exp["impl"] == "dot_seq"]
            .set_index(["N", "pattern"])["t_compute_median"]
            .to_dict()
        )
        for n_val, g_n in g_exp.groupby("N"):
            for (impl, var), g in g_n.groupby(["impl", "variant"]):
                if impl == "dot_seq":
                    continue
                g = g.sort_values("p")
                lbl = f"{impl}-{var} (N={int(n_val):.0e})"
                t1 = seq_map.get((n_val, g["pattern"].iloc[0]), np.nan)
                if pd.notna(t1):
                    s_med = g["speedup"]
                    s_lo = np.maximum(0.0, s_med - (t1 / g["t_compute_q3"]))
                    s_hi = np.maximum(0.0, (t1 / g["t_compute_q1"]) - s_med)
                    ax1.errorbar(g["p"], s_med, yerr=[s_lo, s_hi], marker="o", capsize=3, label=lbl)
                else:
                    ax1.plot(g["p"], g["speedup"], marker="o", label=lbl)

                bw_med = g["bandwidth_gbs"]
                bw_lo = np.maximum(0.0, bw_med - (16.0 * n_val / (g["t_compute_q3"] * 1e9)))
                bw_hi = np.maximum(0.0, (16.0 * n_val / (g["t_compute_q1"] * 1e9)) - bw_med)
                ax2.errorbar(g["p"], bw_med, yerr=[bw_lo, bw_hi], marker="s", capsize=3, label=lbl)

        p_max = int(g_exp["p"].max())
        ps_ideal = np.arange(1, p_max + 1)
        ax1.plot(ps_ideal, ps_ideal, "k--", alpha=0.6, label="Ideal (y = p)")
        ax1.set_title("A1 Dot Product Speedup vs p (Median ± IQR)")
        ax1.set_xlabel("Threads / Ranks (p)")
        ax1.set_ylabel("Speedup (T_seq / T_p)")
        ax1.legend(fontsize=8)

        ax2.set_title("A1 Effective Memory Bandwidth vs p (Median ± IQR)")
        ax2.set_xlabel("Threads / Ranks (p)")
        ax2.set_ylabel("Bandwidth (GB/s)")
        ax2.legend(fontsize=8)

        if env_note:
            fig.suptitle(f"A1 Benchmark ({exp_name}) — {env_note}", fontsize=11)
        plt.tight_layout()
        out_file = os.path.join(out_dir, f"{exp_name}_scaling.png")
        plt.savefig(out_file)
        plt.close(fig)
        print(f"[plot] Saved {out_file}")


def speedup_iqr(g: pd.DataFrame) -> tuple:
    """IQR error bars for speedup = T1 / t_compute_median: the band is T1/q3 .. T1/q1."""
    s = g["speedup"].to_numpy(dtype=float)
    t1 = s * g["t_compute_median"].to_numpy(dtype=float)
    lo = np.maximum(0.0, s - t1 / g["t_compute_q3"].to_numpy(dtype=float))
    hi = np.maximum(0.0, t1 / g["t_compute_q1"].to_numpy(dtype=float) - s)
    return np.nan_to_num(lo), np.nan_to_num(hi)


def plot_e1(df: pd.DataFrame, out_dir: str, env_note: str) -> None:
    e1 = df[df["exp"] == "e1_strong_scaling"]
    if e1.empty:
        return

    for n_val, g_n in e1.groupby("N"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
        for (impl, var), g in g_n.groupby(["impl", "variant"]):
            if impl == "seq":
                continue
            g = g.sort_values("p")
            lbl = f"{impl}-{var}" if var != "-" else impl
            lo, hi = speedup_iqr(g)
            p_arr = g["p"].to_numpy(dtype=float)
            ax1.errorbar(g["p"], g["speedup"], yerr=[lo, hi], marker="o", capsize=3, label=lbl)
            ax2.errorbar(g["p"], g["efficiency"] * 100.0, yerr=[lo / p_arr * 100.0, hi / p_arr * 100.0],
                         marker="s", capsize=3, label=lbl)

        p_max = int(g_n["p"].max())
        p_line = np.array([1, p_max])
        ax1.plot(p_line, p_line, "k--", alpha=0.6, label="Ideal (y = p)")
        ax1.set_title(f"E1 Strong Scaling Speedup (N={int(n_val):.0e}, Median ± IQR)")
        ax1.set_xlabel("Threads / Ranks (p)")
        ax1.set_ylabel("Speedup (T_seq / T_p)")
        ax1.legend(fontsize=8)

        ax2.axhline(100.0, color="k", linestyle="--", alpha=0.5, label="Ideal (100%)")
        ax2.set_title(f"E1 Parallel Efficiency (N={int(n_val):.0e}, Median ± IQR)")
        ax2.set_xlabel("Threads / Ranks (p)")
        ax2.set_ylabel("Efficiency (%)")
        ax2.legend(fontsize=8)

        if env_note:
            fig.suptitle(f"D=16, K=16, uniform, kmeans++, 20 iters — {env_note}", fontsize=10)
        plt.tight_layout()
        out_file = os.path.join(out_dir, f"e1_scaling_n{int(n_val)}.png")
        plt.savefig(out_file)
        plt.close(fig)
        print(f"[plot] Saved {out_file}")


def grouped_bar_with_iqr(
    sub: pd.DataFrame, group_col: str, series_col: str,
    title: str, xlabel: str, ylabel: str, out_file: str,
    y_col: str = "t_compute", env_note: str = "",
) -> None:
    if sub.empty:
        return
    sub = sub.copy()
    sub["_series"] = sub.apply(label_series, axis=1) if series_col == "_series" else sub[series_col].astype(str)
    groups = sorted(sub[group_col].unique())
    series_list = list(dict.fromkeys(sub["_series"]))
    x = np.arange(len(groups))
    width = 0.8 / max(1, len(series_list))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, s_name in enumerate(series_list):
        vals, err_lo, err_hi = [], [], []
        for g_val in groups:
            hit = sub[(sub[group_col] == g_val) & (sub["_series"] == s_name)]
            if hit.empty:
                vals.append(0.0); err_lo.append(0.0); err_hi.append(0.0)
            else:
                r = hit.iloc[0]
                med = float(r[f"{y_col}_median"])
                q1 = float(r[f"{y_col}_q1"])
                q3 = float(r[f"{y_col}_q3"])
                vals.append(med)
                err_lo.append(max(0.0, med - q1))
                err_hi.append(max(0.0, q3 - med))
        offset = (i - (len(series_list) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width * 0.9, label=s_name,
               yerr=[err_lo, err_hi], capsize=3)

    ax.set_xticks(x)
    ax.set_xticklabels([str(g) for g in groups])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n{env_note}" if env_note else title)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close(fig)
    print(f"[plot] Saved {out_file}")


def plot_e2_to_e8(df: pd.DataFrame, out_dir: str, env_note: str) -> None:
    grouped_bar_with_iqr(
        df[df["exp"] == "e2_clusters"], "K", "_series",
        "E2: Compute Time vs Cluster Count K (Median ± IQR)",
        "Clusters (K)", "Compute Time (s)",
        os.path.join(out_dir, "e2_clusters.png"), env_note=env_note,
    )

    e3 = df[df["exp"] == "e3_dimensions"]
    if not e3.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for (impl, var), g in e3[e3["impl"] != "seq"].groupby(["impl", "variant"]):
            g = g.sort_values("D")
            lbl = f"{impl}-{var}" if var != "-" else impl
            lo, hi = speedup_iqr(g)
            ax.errorbar(g["D"], g["speedup"], yerr=[lo, hi], marker="o", capsize=3, label=lbl)
        ax.set_title(f"E3: Speedup vs Dimension D (Median ± IQR)\n{env_note}" if env_note else "E3: Speedup vs Dimension D (Median ± IQR)")
        ax.set_xlabel("Dimension (D)")
        ax.set_ylabel("Speedup (T_seq / T_p)")
        ax.legend()
        plt.tight_layout()
        p = os.path.join(out_dir, "e3_dimensions.png")
        plt.savefig(p); plt.close(fig)
        print(f"[plot] Saved {p}")

    e4 = df[df["exp"] == "e4_skewed"]
    if not e4.empty:
        e4_mod = e4.copy()
        e4_mod["case"] = e4_mod["dist"] + "_K" + e4_mod["K"].astype(str)
        grouped_bar_with_iqr(
            e4_mod, "case", "_series",
            "E4: Uniform vs Skewed Contention (Median ± IQR)",
            "Distribution & K", "Compute Time (s)",
            os.path.join(out_dir, "e4_skewed.png"), env_note=env_note,
        )

    grouped_bar_with_iqr(
        df[df["exp"] == "e5_false_sharing"], "p", "_series",
        "E5: False Sharing Impact (local padded vs local-nopad, K=4)",
        "Threads (p)", "Compute Time (s)",
        os.path.join(out_dir, "e5_false_sharing.png"), env_note=env_note,
    )

    e6 = df[df["exp"] == "e6_weak_scaling"]
    if not e6.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for (impl, var), g in e6.groupby(["impl", "variant"]):
            g = g.sort_values("p")
            lbl = f"{impl}-{var}" if var != "-" else impl
            med = g["t_compute_median"]
            err_lo = np.maximum(0.0, med - g["t_compute_q1"])
            err_hi = np.maximum(0.0, g["t_compute_q3"] - med)
            ax.errorbar(g["p"], med, yerr=[err_lo, err_hi], marker="o", capsize=4, label=lbl)
        ax.set_title(f"E6: Weak Scaling (N = p × 1e6, Median ± IQR)\n{env_note}" if env_note else "E6: Weak Scaling")
        ax.set_xlabel("Threads / Ranks (p)")
        ax.set_ylabel("Compute Time (s) [Ideal = Flat]")
        ax.legend()
        plt.tight_layout()
        p = os.path.join(out_dir, "e6_weak_scaling.png")
        plt.savefig(p); plt.close(fig)
        print(f"[plot] Saved {p}")

    e7 = df[df["exp"] == "e7_convergence"]
    if not e7.empty:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4.2))
        inits = e7["init"].tolist()
        it_med = e7["iters_median"]
        it_lo = np.maximum(0.0, it_med - e7.get("iters_q1", it_med))
        it_hi = np.maximum(0.0, e7.get("iters_q3", it_med) - it_med)
        ax1.bar(inits, it_med, yerr=[it_lo, it_hi], capsize=4)
        ax1.set_title("E7: Iterations to Convergence (Median ± IQR)")
        ax1.set_ylabel("Iterations")
        ax2.bar(inits, e7["sse_median"], yerr=[np.zeros(len(e7)), e7["sse_iqr"].fillna(0.0)], capsize=4)
        ax2.set_title("E7: Final SSE (Median ± IQR)")
        ax2.set_ylabel("SSE")
        ax3.bar(inits, e7["ari_median"].fillna(0.0), yerr=[np.zeros(len(e7)), e7["ari_iqr"].fillna(0.0)], capsize=4)
        ax3.set_title("E7: Adjusted Rand Index (ARI)")
        ax3.set_ylabel("ARI (1.0 = Exact)")
        ax3.set_ylim(0.0, 1.05)
        plt.tight_layout()
        p = os.path.join(out_dir, "e7_convergence.png")
        plt.savefig(p); plt.close(fig)
        print(f"[plot] Saved {p}")

    e8 = df[df["exp"] == "e8_breakdown"]
    if not e8.empty:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        labels = [label_series(r) for _, r in e8.iterrows()]
        x = np.arange(len(labels))
        phases = [
            ("t_io_median", "I/O"),
            ("t_init_median", "Init"),
            ("t_assign_median", "Assign"),
            ("t_update_median", "Update"),
            ("t_comm_median", "Comm"),
        ]
        bottom = np.zeros(len(labels))
        for col, name in phases:
            vals = e8[col].fillna(0.0).to_numpy()
            ax.bar(x, vals, bottom=bottom, label=name)
            bottom += vals
        # IQR of the whole run (t_total), drawn on top of the stacked phase medians
        tot_lo = np.maximum(0.0, (e8["t_total_median"] - e8["t_total_q1"]).fillna(0.0).to_numpy())
        tot_hi = np.maximum(0.0, (e8["t_total_q3"] - e8["t_total_median"]).fillna(0.0).to_numpy())
        ax.errorbar(x, bottom, yerr=[tot_lo, tot_hi], fmt="none", ecolor="k", capsize=4, label="IQR of t_total")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Median Time (s)")
        ax.set_title(f"E8: Phase Time Breakdown (--no-fuse)\n{env_note}" if env_note else "E8: Phase Time Breakdown")
        ax.legend()
        plt.tight_layout()
        p = os.path.join(out_dir, "e8_breakdown.png")
        plt.savefig(p); plt.close(fig)
        print(f"[plot] Saved {p}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot benchmark figures from summary CSVs.")
    p.add_argument("--summary", default="results/summary.csv", help="K-means summary CSV")
    p.add_argument("--a1-summary", default="results/a1_summary.csv", help="A1 summary CSV")
    p.add_argument("--env", default="results/env.json", help="Environment JSON path")
    p.add_argument("--out-dir", default="results/figures", help="Output PNG directory")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    env_note = load_env_subtitle(args.env)

    if os.path.exists(args.a1_summary):
        a1_df = pd.read_csv(args.a1_summary)
        plot_a1(a1_df, args.out_dir, env_note)

    if os.path.exists(args.summary):
        km_df = pd.read_csv(args.summary)
        plot_e1(km_df, args.out_dir, env_note)
        plot_e2_to_e8(km_df, args.out_dir, env_note)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
