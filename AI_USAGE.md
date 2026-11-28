# Nhật ký sử dụng AI (AI Usage Log)

Ghi nhận đầy đủ các lần sử dụng công cụ AI trong suốt quá trình thực hiện đồ án TTSS (Chủ đề 6: K-means song song + Bài chung A1), kèm phần nhóm tự kiểm tra, chỉnh sửa và commit/issue liên quan.

| # | Ngày | Thành viên | Công cụ / Model | Mục đích | Phần nhóm tự sửa & kiểm chứng | Commit / PR liên quan |
|---|---|---|---|---|---|---|
| 1 | 2026-11-28 | M (`@latdat`) | Antigravity | Lập kế hoạch triển khai chi tiết (Implementation Plan), rà soát hợp đồng header H1, thiết kế pipeline A1/MPI/benchmarking và phát hiện bẫy kỹ thuật (padding header `.bin`, `aligned_alloc` trên MinGW vs POSIX, tràn `int` trong `MPI_Scatterv`). | Thành viên M rà soát đối chiếu toàn bộ thiết kế với tài liệu môn học và thông số phần cứng thực tế (Ryzen 9 7945HX), phê duyệt lộ trình chia PR. | PR #1 (`chore/repo-scaffold-h1`) |
