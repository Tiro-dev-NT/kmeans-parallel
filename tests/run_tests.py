#!/usr/bin/env python3
"""Automated test suite verifying A1 dot product and K-means implementations."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import numpy as np
from sklearn.metrics import adjusted_rand_score


def bin_path(name: str) -> str:
    ext = ".exe" if os.name == "nt" else ""
    p = os.path.join("bin", f"{name}{ext}")
    if os.path.exists(p):
        return p
    return os.path.join("bin", name)


def mpi_cmd(np_val: int, extra_args: list[str]) -> list[str]:
    cpu_cnt = os.cpu_count() or 1
    cmd = ["mpirun", "-np", str(np_val)]
    if np_val > cpu_cnt:
        cmd.append("--oversubscribe")
    return cmd + extra_args


def run_json_cmd(cmd: list[str], env_extra: dict[str, str] | None = None) -> dict:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if not lines:
        raise AssertionError(f"No JSON output from {' '.join(cmd)}")
    return json.loads(lines[-1])


def assert_rel_close(actual: float, expected: float, tol: float, ctx: str) -> None:
    denom = max(abs(expected), 1.0)
    err = abs(actual - expected) / denom
    if err >= tol:
        raise AssertionError(
            f"{ctx}: actual={actual:.15g} expected={expected:.15g} rel_err={err:.3e} >= {tol:.1e}"
        )


def synth_dot_expected(n: int) -> float:
    idx = np.arange(n, dtype=np.int64)
    a = 1.0 + (idx % 97) * 0.01
    b = 1.0 / (1.0 + (idx % 53))
    return float(np.dot(a, b))


def test_dot_suite(verbose: bool) -> tuple[int, int]:
    passed = 0
    skipped = 0
    has_mpi = shutil.which("mpirun") is not None

    cases = [
        ("verify", 1000, 1000 * 999 / 2.0),
        ("verify", 100003, 100003 * 100002 / 2.0),
        ("verify", 0, 0.0),
        ("synth", 50000, synth_dot_expected(50000)),
    ]

    seq_bin = bin_path("dot_seq")
    if os.path.exists(seq_bin):
        for pat, n, exp in cases:
            rec = run_json_cmd([seq_bin, "--n", str(n), "--pattern", pat])
            assert_rel_close(rec["result"], exp, 1e-12, f"dot_seq({pat}, N={n})")
            passed += 1
        if verbose:
            print(f"[PASS] dot_seq ({len(cases)} cases)")
    else:
        skipped += 1
        print("[SKIP] bin/dot_seq not built")

    omp_bin = bin_path("dot_omp")
    if os.path.exists(omp_bin):
        omp_cases = 0
        for var in ("reduction", "atomic", "critical"):
            for th in (1, 4):
                for pat, n, exp in cases:
                    if var in ("atomic", "critical") and n > 20000:
                        continue
                    rec = run_json_cmd(
                        [omp_bin, "--n", str(n), "--threads", str(th),
                         "--variant", var, "--pattern", pat],
                        {"OMP_NUM_THREADS": str(th)},
                    )
                    assert_rel_close(
                        rec["result"], exp, 1e-12,
                        f"dot_omp({var}, t={th}, {pat}, N={n})",
                    )
                    passed += 1
                    omp_cases += 1
        if verbose:
            print(f"[PASS] dot_omp ({omp_cases} cases)")
    else:
        skipped += 1
        print("[SKIP] bin/dot_omp not built")

    mpi_bin = bin_path("dot_mpi")
    if os.path.exists(mpi_bin) and has_mpi:
        mpi_cases = 0
        for np_val in (1, 3, 4):
            for pat, n, exp in cases:
                rec = run_json_cmd(
                    mpi_cmd(np_val, [mpi_bin, "--n", str(n), "--pattern", pat])
                )
                assert_rel_close(
                    rec["result"], exp, 1e-12,
                    f"dot_mpi(np={np_val}, {pat}, N={n})",
                )
                passed += 1
                mpi_cases += 1
        if verbose:
            print(f"[PASS] dot_mpi ({mpi_cases} cases)")
    else:
        skipped += 1
        print("[SKIP] bin/dot_mpi or mpirun unavailable")

    return passed, skipped


def write_bin_and_init(
    tmpdir: str, name: str, x: np.ndarray, centroids: np.ndarray
) -> tuple[str, str]:
    n, d = x.shape
    k, d2 = centroids.shape
    assert d == d2
    bpath = os.path.join(tmpdir, f"{name}.bin")
    ipath = os.path.join(tmpdir, f"{name}.init.bin")
    with open(bpath, "wb") as fb:
        fb.write(struct.pack("<qi", n, d))
        np.ascontiguousarray(x, dtype="<f8").tofile(fb)
    with open(ipath, "wb") as fi:
        fi.write(struct.pack("<ii", k, d))
        np.ascontiguousarray(centroids, dtype="<f8").tofile(fi)
    return bpath, ipath


def run_kmeans_backends(
    data_bin: str, k: int, init_file: str, max_iter: int, tol: float,
    tmp_dir: str, prefix: str,
) -> dict[str, dict]:
    results: dict[str, dict] = {}
    has_mpi = shutil.which("mpirun") is not None

    seq_bin = bin_path("kmeans_seq")
    if os.path.exists(seq_bin):
        for fuse_flag, fuse_tag in (([], "fuse"), (["--no-fuse"], "nofuse")):
            lbl = os.path.join(tmp_dir, f"{prefix}_seq_{fuse_tag}.lbl")
            rec = run_json_cmd([
                seq_bin, "--input", data_bin, "--k", str(k),
                "--init", "file", "--init-file", init_file,
                "--max-iter", str(max_iter), "--tol", str(tol),
                "--labels-out", lbl, *fuse_flag,
            ])
            rec["_labels_path"] = lbl
            results[f"seq_{fuse_tag}"] = rec

    omp_bin = bin_path("kmeans_omp")
    if os.path.exists(omp_bin):
        for var in ("atomic", "critical", "local", "local-nopad", "reduction"):
            for th in (1, 4):
                lbl = os.path.join(tmp_dir, f"{prefix}_omp_{var}_t{th}.lbl")
                rec = run_json_cmd(
                    [
                        omp_bin, "--input", data_bin, "--k", str(k),
                        "--init", "file", "--init-file", init_file,
                        "--max-iter", str(max_iter), "--tol", str(tol),
                        "--threads", str(th), "--variant", var,
                        "--labels-out", lbl,
                    ],
                    {"OMP_NUM_THREADS": str(th)},
                )
                rec["_labels_path"] = lbl
                results[f"omp_{var}_t{th}"] = rec

    mpi_bin = bin_path("kmeans_mpi")
    if os.path.exists(mpi_bin) and has_mpi:
        for np_val in (1, 3, 4):
            for fuse_flag, fuse_tag in (([], "fuse"), (["--no-fuse"], "nofuse")):
                if fuse_tag == "nofuse" and np_val != 3:
                    continue
                lbl = os.path.join(tmp_dir, f"{prefix}_mpi_p{np_val}_{fuse_tag}.lbl")
                rec = run_json_cmd(mpi_cmd(np_val, [
                    mpi_bin, "--input", data_bin, "--k", str(k),
                    "--init", "file", "--init-file", init_file,
                    "--max-iter", str(max_iter), "--tol", str(tol),
                    "--labels-out", lbl, *fuse_flag,
                ]))
                rec["_labels_path"] = lbl
                results[f"mpi_p{np_val}_{fuse_tag}"] = rec

    return results


def test_kmeans_suite(require_kmeans: bool, verbose: bool) -> tuple[int, int]:
    passed = 0
    skipped = 0

    with tempfile.TemporaryDirectory(prefix="km_test_") as tmp:
        # 1. Standard uniform fixture vs scikit-learn reference
        u_bin = "tests/data/small_uniform_n300_d4_k3.bin"
        u_lbl = "tests/data/small_uniform_n300_d4_k3.labels"
        u_init = "tests/data/small_uniform_n300_d4_k3.init.bin"
        sk_out = run_json_cmd([
            sys.executable, "tools/ref_sklearn.py",
            "--input", u_bin, "--k", "3", "--labels", u_lbl,
            "--init", "file", "--init-file", u_init,
            "--max-iter", "15", "--tol", "0",
        ])
        assert abs(sk_out["ari"] - 1.0) < 1e-12
        true_u = np.fromfile(u_lbl, dtype="<i4")

        res_u = run_kmeans_backends(u_bin, 3, u_init, 15, 0.0, tmp, "uni")
        if not res_u:
            if require_kmeans:
                raise AssertionError("No kmeans C binaries built (--require-kmeans set)")
            skipped += 1
            print("[SKIP] kmeans_* binaries not built yet (waiting for common/*.c)")
            return passed, skipped

        for name, rec in res_u.items():
            assert_rel_close(rec["sse"], sk_out["sse"], 1e-9, f"uniform/{name} SSE")
            pred = np.fromfile(rec["_labels_path"], dtype="<i4")
            ari = adjusted_rand_score(true_u, pred)
            if ari < 0.999:
                raise AssertionError(f"uniform/{name} ARI={ari:.4f} < 0.999")
            passed += 1
        if verbose:
            print(f"[PASS] K-means uniform vs sklearn ({len(res_u)} runs)")

        # 2. Prime N=101 (non-divisible for MPI Scatterv) & skewed N=400
        p_bin = "tests/data/small_n101_d8_k5.bin"
        p_init = os.path.join(tmp, "p101.init.bin")
        subprocess.run([
            sys.executable, "tools/gen_data.py",
            "--init-from-bin", p_bin, "--k", "5", "--init-out", p_init,
        ], check=True)
        sk_p = run_json_cmd([
            sys.executable, "tools/ref_sklearn.py",
            "--input", p_bin, "--k", "5",
            "--init", "file", "--init-file", p_init,
            "--max-iter", "15", "--tol", "0",
        ])
        res_p = run_kmeans_backends(p_bin, 5, p_init, 15, 0.0, tmp, "prime")
        for name, rec in res_p.items():
            assert_rel_close(rec["sse"], sk_p["sse"], 1e-9, f"prime101/{name} SSE")
            passed += 1
        if verbose:
            print(f"[PASS] K-means non-divisible N=101 ({len(res_p)} runs)")

        # 3. Edge cases: N < p (N=3, K=2), K=1, K=N, D=1, empty cluster preservation
        rng = np.random.default_rng(7)
        edge_specs = [
            ("n_lt_p", rng.normal(size=(3, 4)), np.array([[0.0]*4, [1.0]*4])),
            ("k1", rng.normal(size=(25, 3)), np.array([[0.5, -0.5, 0.1]])),
            ("k_eq_n", np.arange(24, dtype=np.float64).reshape(12, 2),
             np.arange(24, dtype=np.float64).reshape(12, 2)),
            ("d1", np.concatenate([rng.normal(-10, 0.2, (20, 1)), rng.normal(10, 0.2, (20, 1))]),
             np.array([[-9.0], [9.0]])),
            ("empty_cluster", rng.normal(0.0, 0.5, size=(40, 2)),
             np.array([[0.0, 0.0], [1.0e6, 1.0e6]])),
        ]
        for edge_name, x_arr, c_arr in edge_specs:
            eb, ei = write_bin_and_init(tmp, edge_name, x_arr, c_arr)
            eres = run_kmeans_backends(eb, c_arr.shape[0], ei, 10, 1e-9, tmp, edge_name)
            sses = [r["sse"] for r in eres.values()]
            for s_val in sses:
                if not np.isfinite(s_val):
                    raise AssertionError(f"edge/{edge_name} produced non-finite SSE={s_val}")
            if len(sses) > 1:
                ref_s = sses[0]
                for ename, erec in eres.items():
                    assert_rel_close(erec["sse"], ref_s, 1e-9, f"edge/{edge_name}/{ename}")
            passed += len(eres)
        if verbose:
            print(f"[PASS] K-means edge cases (N<p, K=1, K=N, D=1, empty cluster)")

    return passed, skipped


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run TTSS test suite.")
    p.add_argument("--verbose", action="store_true", help="Print detailed pass info")
    p.add_argument(
        "--require-kmeans",
        action="store_true",
        help="Fail if kmeans_seq/omp/mpi binaries are missing",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    p1, s1 = test_dot_suite(args.verbose)
    p2, s2 = test_kmeans_suite(args.require_kmeans, args.verbose)
    print(f"Summary: {p1 + p2} checks passed, {s1 + s2} targets skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
