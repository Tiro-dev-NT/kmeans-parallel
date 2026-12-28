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

> **Python trong venv:** Makefile mặc định gọi `python3` của hệ thống. Nếu thư viện chỉ cài trong `.venv`, thêm `PYTHON=.venv/bin/python` vào **mỗi** lệnh `make test`, `make bench`, `make analyze`, `make plot` (ví dụ `make test PYTHON=.venv/bin/python`); thiếu thì sẽ báo `ModuleNotFoundError`.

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

> **Lưu ý về ThreadSanitizer với GCC:** libgomp (runtime OpenMP của GCC) không được TSan theo dõi, nên `make tsan` có thể báo cảnh báo **giả** ngay cả với chương trình đúng (đã thử: một chương trình đối chứng không có tranh chấp vẫn bị báo). Vì vậy nhóm kiểm tranh chấp dữ liệu bằng **phép thử ép tải**: N = 100 000, D = 16, K = 16; 5 biến thể × có/không `--no-fuse` × 10 lần × 12 luồng; nhãn phải trùng từng byte với bản tuần tự và SSE lệch < 1e-9 (kết quả ngày 12/12: đạt 100/100 lần). TSan chính xác cần clang + libomp (`sudo apt install clang libomp-dev`).

---

## 4. Định dạng dữ liệu & Tham số CLI

### Định dạng nhị phân `.bin`
- Byte `[0..7]`: `int64_t N` (little-endian, số điểm)
- Byte `[8..11]`: `int32_t D` (little-endian, số chiều)
- Byte `[12..]`: `N * D` giá trị `double` (IEEE-754 float64, row-major)

### Tham số dòng lệnh (`kmeans_seq`, `kmeans_omp`, `kmeans_mpi`)

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--input FILE` | (bắt buộc) | Tệp dữ liệu `.bin` |
| `--k K` | (bắt buộc) | Số cụm, K ≥ 1 |
| `--init random\|kmeans++\|file` | `kmeans++` | Cách chọn tâm ban đầu (chạy tuần tự, mọi bản dùng chung một tâm đầu) |
| `--init-file FILE` | | Tệp tâm ban đầu, bắt buộc khi `--init file` |
| `--seed S` | `42` | Hạt giống ngẫu nhiên cho khởi tạo |
| `--max-iter N` | `20` | Số vòng tối đa |
| `--tol T` | `0` | Dừng sớm khi độ dịch tâm < T; `0` = luôn chạy đủ `--max-iter` vòng |
| `--threads P` | `1` | Số luồng (OpenMP); MPI dùng số tiến trình của `mpirun -np` |
| `--variant V` | `-` (= `reduction`) | Chỉ OpenMP: cách cộng dồn `sum`/`count`, xem bảng dưới |
| `--no-fuse` | (tắt) | Tách vòng gán và vòng cộng dồn thành 2 vòng riêng (để đo từng pha, E8) |
| `--labels-out FILE` | | Ghi nhãn từng điểm (int32) |
| `--out FILE` | stdout | Ghi kết quả JSONL |
| `--rep R` | `0` | Số thứ tự lần đo, chỉ ghi vào kết quả |

| `--variant` | Cách cộng dồn |
|---|---|
| `atomic` | `#pragma omp atomic` cho từng phép cộng vào mảng chung |
| `critical` | Một vùng `critical` bọc cả khối cộng của một điểm |
| `local` | Mỗi luồng một bản `sum`/`count` riêng, đệm tới 64 byte, gộp theo thứ tự luồng |
| `local-nopad` | Như `local` nhưng không đệm (cố ý để đo false sharing, E5) |
| `reduction` | `reduction(+:sum[0:K*D]) reduction(+:count[0:K])` của OpenMP (mặc định) |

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
# Chạy thử pipeline (A1 smoke < 1 phút)
python3 scripts/run_bench.py --config scripts/configs/smoke.yaml --skip-missing

# Kết quả tách theo máy: results/<máy>/ (cấu hình ở scripts/configs/<máy>/)
# Máy M (máy chính): A1 + E1-E8. Trước khi đo, chạy `lscpu` và sửa physical_cores, p_list trong scripts/configs/may-M/ cho khớp số lõi vật lý
make env MAY=may-M        # ghi results/may-M/env.json
make bench MAY=may-M      # chạy mọi cấu hình trong scripts/configs/may-M/
make analyze MAY=may-M    # median, IQR, speedup, Karp-Flatt -> results/may-M/summary.csv
make plot MAY=may-M       # biểu đồ -> results/may-M/figures/

# Máy L (6 lõi / 12 luồng): A1 + E1-E8 (E2, E3, E4, E7, E8 ở p = 6; E5 quét p = 2, 4, 6, 12; E6 quét p = 1, 2, 4, 6, 12)
make env MAY=may-L && make bench MAY=may-L && make analyze MAY=may-L && make plot MAY=may-L
```
