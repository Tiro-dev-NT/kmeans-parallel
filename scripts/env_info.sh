#!/usr/bin/env bash
set -euo pipefail

OUT_PATH="${1:-results/env.json}"
mkdir -p "$(dirname "$OUT_PATH")"

python3 - "$OUT_PATH" <<'PY'
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone


def run_cmd(cmd: list[str]) -> str:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if res.returncode == 0:
            return res.stdout.strip()
        return (res.stdout + "\n" + res.stderr).strip()
    except Exception:
        return ""


lscpu_raw = run_cmd(["lscpu"])
lscpu_map = {}
for line in lscpu_raw.splitlines():
    if ":" in line:
        k, v = line.split(":", 1)
        lscpu_map[k.strip()] = v.strip()

mem_total_bytes = None
free_raw = run_cmd(["free", "-b"])
for line in free_raw.splitlines():
    if line.startswith("Mem:"):
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            mem_total_bytes = int(parts[1])

is_wsl = False
proc_ver = ""
if os.path.exists("/proc/version"):
    with open("/proc/version", "r", encoding="utf-8", errors="ignore") as f:
        proc_ver = f.read().strip()
        is_wsl = "microsoft" in proc_ver.lower()

os_pretty = platform.platform()
if os.path.exists("/etc/os-release"):
    with open("/etc/os-release", "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("PRETTY_NAME="):
                os_pretty = line.split("=", 1)[1].strip().strip('"')
                break

def first_line(cmd: list[str]) -> str:
    # Empty output must not crash: Ubuntu's Open MPI 5 prints `mpirun --version` to stderr only, exit 0.
    if not shutil.which(cmd[0]):
        return ""
    lines = run_cmd(cmd).splitlines()
    return lines[0] if lines else ""


gcc_ver = first_line(["gcc", "--version"])
mpicc_ver = first_line(["mpicc", "--version"])
mpirun_ver = first_line(["mpirun", "--version"]) or first_line(["ompi_info", "--version"])

openmp_macro = ""
if shutil.which("gcc"):
    try:
        res = subprocess.run(
            ["gcc", "-fopenmp", "-dM", "-E", "-x", "c", "/dev/null"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        for line in res.stdout.splitlines():
            if "_OPENMP" in line:
                openmp_macro = line.strip()
                break
    except Exception:
        pass

git_sha = run_cmd(["git", "rev-parse", "--short", "HEAD"])

env = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "git_commit": git_sha,
    "os": os_pretty,
    "kernel": platform.release(),
    "is_wsl2": is_wsl,
    "arch": platform.machine(),
    "cpu_model": lscpu_map.get("Model name", platform.processor()),
    "sockets": lscpu_map.get("Socket(s)", ""),
    "cores_per_socket": lscpu_map.get("Core(s) per socket", ""),
    "threads_per_core": lscpu_map.get("Thread(s) per core", ""),
    "logical_cpus": lscpu_map.get("CPU(s)", str(os.cpu_count() or "")),
    "l1d_cache": lscpu_map.get("L1d cache", ""),
    "l1i_cache": lscpu_map.get("L1i cache", ""),
    "l2_cache": lscpu_map.get("L2 cache", ""),
    "l3_cache": lscpu_map.get("L3 cache", ""),
    "ram_bytes": mem_total_bytes,
    "ram_gb": round(mem_total_bytes / (1024 ** 3), 2) if mem_total_bytes else None,
    "gcc_version": gcc_ver,
    "mpicc_version": mpicc_ver,
    "mpirun_version": mpirun_ver,
    "openmp_macro": openmp_macro,
    "python_version": sys.version.split()[0],
}

out_path = sys.argv[1]
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(env, f, indent=2)
    f.write("\n")
print(f"Wrote environment metadata to {out_path}")
PY
