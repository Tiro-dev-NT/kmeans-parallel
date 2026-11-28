# Phân công & Đóng góp Thành viên (Contributions)

Dự án thực hiện bởi nhóm 2 thành viên (Chủ đề 6 — K-means song song + Bài chung A1):

## Bảng phân công trách nhiệm (theo `.github/CODEOWNERS`)

| Thành viên | GitHub Handle | Phạm vi phụ trách chính |
|---|---|---|
| **L** (Leader) | `@Tiro-dev-NT` | `src/common/*.c`, `src/kmeans_seq.c`, `src/kmeans_omp.c` (atomic/critical/local/local-nopad/reduction + tối ưu SIMD/first-touch), `src/kmeans_cuda.cu` (tùy chọn), PCAM & báo cáo phần OpenMP |
| **M** (Member 2) | `@latdat` | `src/dot/*` (Bài chung A1: `dot_seq`, `dot_omp`, `dot_mpi`), `src/kmeans_mpi.c`, `tools/*` (`gen_data.py`, `ref_sklearn.py`), `tests/*` (`run_tests.py`, `tests/data/`), `scripts/*` (`env_info.sh`, `run_bench.py`, `analyze.py`, `plot.py`), `README.md`, báo cáo phần A1/MPI/E6/E7/đo đạc & kiểm thử |
| **Dùng chung** | `@Tiro-dev-NT` + `@latdat` | `src/common/*.h`, `Makefile`, `.github/`, `docs/`, `AI_USAGE.md`, `CONTRIBUTIONS.md`, chạy thực nghiệm & luyện bảo vệ |

## Thống kê Git (`git shortlog -sn`)

*(Sẽ được cập nhật đối chiếu bằng `git shortlog -sn --no-merges` trước các mốc `v0.2` và `v1.0`.)*
