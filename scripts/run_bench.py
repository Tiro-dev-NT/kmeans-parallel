#!/usr/bin/env python3
"""Benchmark runner with warmup, interleaved repetitions, CPU pinning, and resume support."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import yaml
from sklearn.metrics import adjusted_rand_score

KMEANS_CSV_COLS = [
    "exp", "impl", "variant", "N", "D", "K", "dist", "init", "seed",
    "p", "fuse", "rep", "iters", "sse", "ari",
    "t_io", "t_init", "t_assign", "t_update", "t_comm", "t_total", "git",
]

A1_CSV_COLS = [
    "exp", "impl", "variant", "N", "pattern", "repeat_kernel",
    "p", "rep", "result", "t_init", "t_compute", "t_comm", "t_total", "git",
]


def exe_name(base: str) -> str:
    ext = ".exe" if os.name == "nt" else ""
    p = os.path.join("bin", f"{base}{ext}")
    if os.path.exists(p):
        return p
    return os.path.join("bin", base)


def get_git_hash() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def dataset_prefix(n: int, d: int, k: int, dist: str, seed: int) -> str:
    return os.path.join("data", f"n{n}_d{d}_k{k}_{dist}_s{seed}")


def ensure_dataset(n: int, d: int, k: int, dist: str, seed: int) -> tuple[str, str]:
    prefix = dataset_prefix(n, d, k, dist, seed)
    bin_path = f"{prefix}.bin"
    labels_path = f"{prefix}.labels"
    if not (os.path.exists(bin_path) and os.path.exists(labels_path)):
        print(f"[data] Generating {bin_path} ...", flush=True)
        os.makedirs("data", exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                "tools/gen_data.py",
                "--n", str(n),
                "--d", str(d),
                "--k", str(k),
                "--dist", dist,
                "--seed", str(seed),
                "--out-prefix", prefix,
            ],
            check=True,
        )
    return bin_path, labels_path


def expand_a1_tasks(exp: dict) -> list[dict]:
    tasks = []
    default_ns = exp.get("ns", [1000000])
    default_p = exp.get("p_list", [1])
    pattern = exp.get("pattern", "verify")
    default_rk = exp.get("repeat_kernel", 1)

    for run in exp["runs"]:
        impl = run["impl"]
        variant = run.get("variant", "-")
        ns = run.get("ns", default_ns)
        ps = run.get("p_list", default_p)
        rk_map = run.get("repeat_kernel_by_n", {})
        for n in ns:
            rk = int(rk_map.get(str(n), rk_map.get(n, run.get("repeat_kernel", default_rk))))
            for p in ps:
                tasks.append({
                    "exp": exp["id"],
                    "kind": "a1",
                    "out_csv": exp["out_csv"],
                    "impl": impl,
                    "variant": variant,
                    "N": int(n),
                    "pattern": pattern,
                    "repeat_kernel": rk,
                    "p": int(p),
                })
    return tasks


def expand_kmeans_tasks(exp: dict) -> list[dict]:
    tasks = []
    default_ns = exp.get("ns", [exp["n"]] if "n" in exp else [1000000])
    ds = exp.get("ds", [exp.get("d", 16)])
    ks = exp.get("ks", [exp.get("k", 16)])
    dists = exp.get("dists", [exp.get("dist", "uniform")])
    inits = exp.get("inits", [exp.get("init", "kmeans++")])
    seeds = exp.get("seeds", [exp.get("seed", 42)])
    max_iter = int(exp.get("max_iter", 20))
    tol = float(exp.get("tol", 0.0))
    fuse = int(exp.get("fuse", 1))
    eval_ari = bool(exp.get("eval_ari", False))
    weak_n_per_p = exp.get("weak_n_per_p", None)

    for run in exp["runs"]:
        impl = run["impl"]
        variant = run.get("variant", "-")
        ps = run["p_list"]
        ns = run.get("ns", default_ns)
        for p in ps:
            n_list = [int(p) * int(weak_n_per_p)] if weak_n_per_p else ns
            for n in n_list:
                for d in ds:
                    for k in ks:
                        for dist in dists:
                            for init_m in inits:
                                for seed in seeds:
                                    tasks.append({
                                        "exp": exp["id"],
                                        "kind": "kmeans",
                                        "out_csv": exp["out_csv"],
                                        "impl": impl,
                                        "variant": variant,
                                        "N": int(n),
                                        "D": int(d),
                                        "K": int(k),
                                        "dist": dist,
                                        "init": init_m,
                                        "seed": int(seed),
                                        "p": int(p),
                                        "max_iter": max_iter,
                                        "tol": tol,
                                        "fuse": fuse,
                                        "eval_ari": eval_ari,
                                    })
    return tasks


def load_done_keys(csv_path: str, kind: str) -> set[tuple]:
    done: set[tuple] = set()
    if not os.path.exists(csv_path):
        return done
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if kind == "a1":
                done.add((
                    row["impl"], row["variant"], int(row["N"]),
                    row["pattern"], int(row["repeat_kernel"]),
                    int(row["p"]), int(row["rep"]), row["git"],
                ))
            else:
                done.add((
                    row["impl"], row["variant"], int(row["N"]), int(row["D"]),
                    int(row["K"]), row["dist"], row["init"], int(row["seed"]),
                    int(row["p"]), int(row["fuse"]), int(row["rep"]), row["git"],
                ))
    return done


def build_command(
    task: dict, rep: int, physical_cores: int, allow_oversubscribe: bool,
    labels_tmp: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    env = os.environ.copy()
    p = task["p"]

    if task["kind"] == "a1":
        bin_path = exe_name(task["impl"])
        args = [
            bin_path,
            "--n", str(task["N"]),
            "--variant", task["variant"],
            "--pattern", task["pattern"],
            "--repeat-kernel", str(task["repeat_kernel"]),
            "--rep", str(rep),
        ]
        if task["impl"] == "dot_omp":
            env["OMP_NUM_THREADS"] = str(p)
            env["OMP_PROC_BIND"] = "close"
            env["OMP_PLACES"] = "cores"
            args += ["--threads", str(p)]
        elif task["impl"] == "dot_mpi":
            mpi_cmd = ["mpirun", "-np", str(p)]
            if p <= physical_cores:
                mpi_cmd += ["--bind-to", "core"]
            elif allow_oversubscribe:
                mpi_cmd += ["--oversubscribe"]
            args = mpi_cmd + args
        return args, env

    # K-means task
    bin_name = f"kmeans_{task['impl']}"
    bin_path = exe_name(bin_name)
    data_bin, _ = ensure_dataset(
        task["N"], task["D"], task["K"], task["dist"], task["seed"]
    )
    args = [
        bin_path,
        "--input", data_bin,
        "--k", str(task["K"]),
        "--init", task["init"],
        "--seed", str(task["seed"]),
        "--max-iter", str(task["max_iter"]),
        "--tol", str(task["tol"]),
        "--rep", str(rep),
    ]
    if task["variant"] != "-":
        args += ["--variant", task["variant"]]
    if task["fuse"] == 0:
        args += ["--no-fuse"]
    if labels_tmp:
        args += ["--labels-out", labels_tmp]

    if task["impl"] == "omp":
        env["OMP_NUM_THREADS"] = str(p)
        env["OMP_PROC_BIND"] = "close"
        env["OMP_PLACES"] = "cores"
        args += ["--threads", str(p)]
    elif task["impl"] == "mpi":
        mpi_cmd = ["mpirun", "-np", str(p)]
        if p <= physical_cores:
            mpi_cmd += ["--bind-to", "core"]
        elif allow_oversubscribe:
            mpi_cmd += ["--oversubscribe"]
        args = mpi_cmd + args
    return args, env


def binary_available(task: dict) -> bool:
    if task["kind"] == "a1":
        b = exe_name(task["impl"])
        if not os.path.exists(b):
            return False
        if task["impl"] == "dot_mpi" and shutil.which("mpirun") is None:
            return False
        return True
    b = exe_name(f"kmeans_{task['impl']}")
    if not os.path.exists(b):
        return False
    if task["impl"] == "mpi" and shutil.which("mpirun") is None:
        return False
    return True


def run_single(
    task: dict, rep: int, physical_cores: int, allow_oversubscribe: bool,
    git_hash: str, is_warmup: bool = False,
) -> dict | None:
    labels_tmp = None
    if not is_warmup and task.get("eval_ari"):
        fd, labels_tmp = tempfile.mkstemp(prefix="km_lbl_", suffix=".bin")
        os.close(fd)

    try:
        cmd, env = build_command(
            task, rep, physical_cores, allow_oversubscribe, labels_tmp=labels_tmp
        )
        res = subprocess.run(
            cmd, env=env, capture_output=True, text=True, check=True
        )
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError(f"Empty JSON stdout from {' '.join(cmd)}")
        rec = json.loads(lines[-1])
        if is_warmup:
            return None

        if task["kind"] == "a1":
            return {
                "exp": task["exp"],
                "impl": rec["impl"],
                "variant": rec["variant"],
                "N": rec["N"],
                "pattern": rec["pattern"],
                "repeat_kernel": rec["repeat_kernel"],
                "p": rec["p"],
                "rep": rep,
                "result": rec["result"],
                "t_init": rec["t_init"],
                "t_compute": rec["t_compute"],
                "t_comm": rec["t_comm"],
                "t_total": rec["t_total"],
                "git": git_hash,
            }

        ari = ""
        if labels_tmp and os.path.exists(labels_tmp):
            _, true_lbl_path = ensure_dataset(
                task["N"], task["D"], task["K"], task["dist"], task["seed"]
            )
            true_lbl = np.fromfile(true_lbl_path, dtype="<i4", count=task["N"])
            pred_lbl = np.fromfile(labels_tmp, dtype="<i4", count=task["N"])
            if pred_lbl.size == task["N"] and true_lbl.size == task["N"]:
                ari = f"{adjusted_rand_score(true_lbl, pred_lbl):.6f}"

        return {
            "exp": task["exp"],
            "impl": rec["impl"],
            "variant": rec["variant"],
            "N": rec["N"],
            "D": rec["D"],
            "K": rec["K"],
            "dist": task["dist"],
            "init": rec["init"],
            "seed": task["seed"],
            "p": rec["p"],
            "fuse": task["fuse"],
            "rep": rep,
            "iters": rec["iters"],
            "sse": rec["sse"],
            "ari": ari,
            "t_io": rec["t_io"],
            "t_init": rec["t_init"],
            "t_assign": rec["t_assign"],
            "t_update": rec["t_update"],
            "t_comm": rec["t_comm"],
            "t_total": rec["t_total"],
            "git": git_hash,
        }
    finally:
        if labels_tmp and os.path.exists(labels_tmp):
            os.remove(labels_tmp)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run structured TTSS benchmarks.")
    p.add_argument("--config", required=True, help="YAML config path")
    p.add_argument("--only", default=None, help="Run only experiment with matching id")
    p.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip configurations whose compiled binary or mpirun is missing",
    )
    p.add_argument(
        "--allow-oversubscribe",
        action="store_true",
        help="Pass --oversubscribe to mpirun when p > physical_cores",
    )
    p.add_argument(
        "--no-interleave",
        action="store_true",
        help="Run all reps of one config together instead of interleaving",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    meta = cfg.get("meta", {})
    physical_cores = int(meta.get("physical_cores", 16))
    warmup = int(meta.get("warmup", 1))
    reps = int(meta.get("reps", 5))
    interleave = bool(meta.get("interleave", True)) and not args.no_interleave
    rng = random.Random(int(meta.get("seed", 42)))
    git_hash = get_git_hash()

    for exp in cfg["experiments"]:
        if args.only and exp["id"] != args.only:
            continue
        kind = exp["kind"]
        tasks = expand_a1_tasks(exp) if kind == "a1" else expand_kmeans_tasks(exp)

        filtered = []
        for t in tasks:
            if not binary_available(t):
                msg = f"Missing binary/mpirun for {t['kind']} impl={t['impl']}"
                if args.skip_missing:
                    print(f"[skip] {msg}", file=sys.stderr)
                    continue
                raise FileNotFoundError(msg)
            filtered.append(t)

        if not filtered:
            print(f"[warn] No runnable tasks in experiment {exp['id']}")
            continue

        out_csv = exp["out_csv"]
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        done_keys = load_done_keys(out_csv, kind)
        cols = A1_CSV_COLS if kind == "a1" else KMEANS_CSV_COLS
        file_exists = os.path.exists(out_csv) and os.path.getsize(out_csv) > 0

        # Pre-generate any missing datasets before timed runs
        if kind == "kmeans":
            seen_ds = set()
            for t in filtered:
                key = (t["N"], t["D"], t["K"], t["dist"], t["seed"])
                if key not in seen_ds:
                    ensure_dataset(*key)
                    seen_ds.add(key)

        warmed = set()
        with open(out_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            if not file_exists:
                writer.writeheader()
                f.flush()

            if interleave:
                schedule = []
                for rep in range(1, reps + 1):
                    batch = list(filtered)
                    rng.shuffle(batch)
                    for t in batch:
                        schedule.append((t, rep))
            else:
                schedule = [(t, rep) for t in filtered for rep in range(1, reps + 1)]

            total_steps = len(schedule)
            for idx, (t, rep) in enumerate(schedule, start=1):
                if kind == "a1":
                    key = (
                        t["impl"], t["variant"], t["N"], t["pattern"],
                        t["repeat_kernel"], t["p"], rep, git_hash,
                    )
                    cfg_id = (t["impl"], t["variant"], t["N"], t["pattern"], t["repeat_kernel"], t["p"])
                else:
                    key = (
                        t["impl"], t["variant"], t["N"], t["D"], t["K"],
                        t["dist"], t["init"], t["seed"], t["p"], t["fuse"], rep, git_hash,
                    )
                    cfg_id = (
                        t["impl"], t["variant"], t["N"], t["D"], t["K"],
                        t["dist"], t["init"], t["seed"], t["p"], t["fuse"],
                    )

                if key in done_keys:
                    continue

                if warmup > 0 and cfg_id not in warmed:
                    for _ in range(warmup):
                        run_single(t, 0, physical_cores, args.allow_oversubscribe, git_hash, is_warmup=True)
                    warmed.add(cfg_id)

                print(f"[{exp['id']} {idx}/{total_steps}] {cfg_id} rep={rep}", flush=True)
                row = run_single(t, rep, physical_cores, args.allow_oversubscribe, git_hash, is_warmup=False)
                if row:
                    writer.writerow(row)
                    f.flush()
                    done_keys.add(key)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
