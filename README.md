# kmeans-parallel

Đồ án cuối kỳ môn Tính toán song song (TTSS) — **Chủ đề 6: K-means (Lloyd) song song (OpenMP & MPI) + Bài chung A1 (Tích vô hướng 2 vector)**.

---

## 1. Yêu cầu môi trường (Linux / WSL2 Ubuntu)

```bash
sudo apt update
sudo apt install -y build-essential gdb valgrind git \
                    openmpi-bin libopenmpi-dev \
                    python3 python3-venv python3-pip
python3 -m venv .venv && source .venv/bin/activate
pip install numpy pandas matplotlib scikit-learn pyyaml
```

> **Windows:** Dùng **WSL2 Ubuntu** (`wsl --install -d Ubuntu`) để có đầy đủ `gcc` (OpenMP), `mpicc`/`mpirun` (OpenMPI), ThreadSanitizer và `env_info.sh`.

---

## 2. Cấu trúc thư mục

```text
kmeans-parallel/
├── Makefile
├── src/
│   ├── common/          # Hợp đồng header H1 + cài đặt dùng chung (I/O, CLI, init, timer, result)
│   ├── dot/             # Bài chung A1: dot_seq.c, dot_omp.c, dot_mpi.c
│   ├── kmeans_seq.c     # K-means tuần tự
│   ├── kmeans_omp.c     # K-means OpenMP (atomic, critical, local, local-nopad, reduction)
│   └── kmeans_mpi.c     # K-means MPI (Scatterv + Bcast + single Allreduce)
├── tools/
│   ├── gen_data.py      # Sinh dữ liệu nhị phân (.bin + .labels + .init.bin)
│   └── ref_sklearn.py   # Tham chiếu scikit-learn (SSE, iters, ARI, Silhouette)
├── tests/
│   ├── data/            # Dữ liệu kiểm thử nhỏ commit sẵn
│   └── run_tests.py     # Bộ kiểm thử chéo A1 & K-means + các ca biên
└── scripts/
    ├── env_info.sh      # Ghi thông số phần cứng & compiler -> results/env.json
    ├── configs/         # Ma trận cấu hình smoke, A1, E1-E8
    ├── run_bench.py     # Chạy đo đạc (warmup + >=5 reps + interleave + resume)
    ├── analyze.py       # Tính median, IQR, speedup, efficiency, Karp-Flatt
    └── plot.py          # Sinh biểu đồ PNG có thanh sai số IQR
```

---

## 3. Biên dịch & Kiểm thử nhanh (< 2 phút)

```bash
# 1. Biên dịch tất cả binary hiện có
make all

# (Nếu chỉ test nhanh OpenMP/tuần tự trên Windows MSYS2 chưa có OpenMPI)
make dot-no-mpi

# 2. Chạy bộ kiểm thử tự động (A1 + K-means vs sklearn)
make test

# 3. Kiểm tra an toàn bộ nhớ & race condition (Linux / WSL2)
make debug && ./bin/dot_omp --n 100000 --threads 4 --variant reduction
make tsan  && OMP_NUM_THREADS=4 ./bin/dot_omp_tsan --n 100000 --threads 4 --variant reduction
```

---

## 4. Định dạng dữ liệu & Tham số CLI

### Định dạng nhị phân `.bin`
- Byte `[0..7]`: `int64_t N` (little-endian, số điểm)
- Byte `[8..11]`: `int32_t D` (little-endian, số chiều)
- Byte `[12..]`: `N * D` giá trị `double` (IEEE-754 float64, row-major)

### Ví dụ chạy thủ công
```bash
# Sinh dữ liệu mẫu 1,000,000 điểm, 16 chiều, 16 cụm (uniform)
python3 tools/gen_data.py --n 1000000 --d 16 --k 16 --dist uniform --seed 42 \
                          --out-prefix data/n1e6_d16_k16

# Chạy K-means OpenMP (8 threads, biến thể reduction, cố định 20 vòng)
OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores \
  ./bin/kmeans_omp --input data/n1e6_d16_k16.bin --k 16 --init kmeans++ --seed 42 \
                   --max-iter 20 --tol 0 --threads 8 --variant reduction

# Chạy K-means MPI (8 ranks)
mpirun -np 8 --bind-to core \
  ./bin/kmeans_mpi --input data/n1e6_d16_k16.bin --k 16 --init kmeans++ --seed 42 \
                   --max-iter 20 --tol 0
```

---

## 5. Tái lập toàn bộ thí nghiệm & Biểu đồ

```bash
# Ghi thông số môi trường -> results/env.json
bash scripts/env_info.sh

# Chạy thử pipeline (A1 smoke < 1 phút)
python3 scripts/run_bench.py --config scripts/configs/smoke.yaml --skip-missing

# Chạy đầy đủ thí nghiệm A1 và E1-E8
python3 scripts/run_bench.py --config scripts/configs/a1_dot.yaml
python3 scripts/run_bench.py --config scripts/configs/e1_strong_scaling.yaml
python3 scripts/run_bench.py --config scripts/configs/e2_to_e8.yaml

# Tổng hợp thống kê (median, IQR, speedup, Karp-Flatt) và vẽ biểu đồ
python3 scripts/analyze.py --input results/raw --out results/summary.csv
python3 scripts/plot.py --summary results/summary.csv --out-dir results/figures
```
