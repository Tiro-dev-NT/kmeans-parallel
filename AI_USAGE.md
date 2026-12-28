# Nhật ký sử dụng AI (AI Usage Log)

## Lịch sử

### 1 - Kế hoạch, giao diện chung, bài A1, bản MPI và bộ đo
- **Thời gian:** 24–28/11/2026
- **Người sử dụng:** Nguyễn Phúc Vinh
- **Công cụ, mô hình:** Antigravity
- **Mục đích:** Lập kế hoạch triển khai, rà soát giao diện chung, thiết kế quy trình cho bài A1, bản MPI và bộ đo.
- **Tóm tắt prompt:** Lập kế hoạch chi tiết theo đề bài; rà soát các tệp tiêu đề dùng chung; chỉ ra các lỗi kỹ thuật dễ gặp.
- **Kết quả:** Kế hoạch chia thành các nhánh nhỏ; cảnh báo ba điểm: phần đệm trong tiêu đề tệp `.bin`, `aligned_alloc` khác nhau giữa MinGW và POSIX, tràn kiểu `int` trong `MPI_Scatterv`.
- **Phần đã sử dụng:** Kế hoạch, thiết kế và các cảnh báo trên.
- **Chỉnh sửa của nhóm:** Đối chiếu thiết kế với tài liệu môn học và thông số máy M, rồi mới duyệt lộ trình.
- **Kiểm chứng:** Dùng hai công cụ khác nhau (Antigravity và Claude) kiểm tra chéo, in kết quả thành bảng đối chiếu, sau đó tự đọc bảng và soát lại từng điểm. Mã nguồn được kiểm bằng `make test`.
- **Commit liên quan:** `d787d68`, `9527ac1`, `894e8e0`, `d790bcc`, `4382b2e`

### 2 - Học khái niệm và bắt đầu phần dùng chung
- **Thời gian:** 02–03/12/2026
- **Người sử dụng:** Nguyễn Tuấn Trường, Nguyễn Phúc Vinh
- **Công cụ, mô hình:** Claude Opus 5.5
- **Mục đích:** Tìm hiểu cách tổ chức phần dùng chung và cách đo thời gian.
- **Tóm tắt prompt:** Giải thích cách đọc giao diện trong tệp tiêu đề và biết cần viết gì trong `timer.c`.
- **Kết quả:** Giải thích đồng hồ đơn điệu, lý do không dùng `omp_get_wtime`, kèm mã mẫu ngắn.
- **Phần đã sử dụng:** `timer.c` viết theo hướng dẫn và mã mẫu.
- **Chỉnh sửa của nhóm:** Thành viên tự tạo tệp, biên dịch và commit.
- **Kiểm chứng:** Biên dịch không cảnh báo; chạy trong bộ kiểm thử chung.
- **Commit liên quan:** `c80f245`

### 3 - Phần dùng chung
- **Thời gian:** 12/12/2026
- **Người sử dụng:** Nguyễn Tuấn Trường
- **Công cụ, mô hình:** Claude Opus 5.5
- **Mục đích:** Hoàn thành phần đọc tham số, đọc dữ liệu, khởi tạo tâm và ghi kết quả.
- **Tóm tắt prompt:** Viết xong phần dùng chung theo các tệp tiêu đề nhóm đã thống nhất.
- **Kết quả:** Mã của `cli.c`, `dataset.c`, `init.c`, `result.c`.
- **Phần đã sử dụng:** Toàn bộ bốn tệp.
- **Chỉnh sửa của nhóm:** Giữ nguyên giao diện nhóm đã chốt.
- **Kiểm chứng:** 42 phép tự kiểm cho phần dùng chung; sau đó là 144 mục của `make test`.
- **Commit liên quan:** `ced2929`

### 4 - Bản OpenMP, bản MPI, cấu hình đo và sửa lỗi
- **Thời gian:** 10–13/12/2026
- **Người sử dụng:** Nguyễn Tuấn Trường, Nguyễn Phúc Vinh
- **Công cụ, mô hình:** Claude Opus 5.5, Antigravity
- **Mục đích:** Trường: dựng bản chạy thử đầy đủ, cấu hình đo cho hai máy, tìm lỗi. Vinh: bản MPI và sửa lỗi bản OpenMP.
- **Tóm tắt prompt:** Dựng phần chạy thử đầy đủ như khi hoàn thành để chạy được trên cả hai máy.
- **Kết quả:** Mã `kmeans_omp.c` với năm biến thể; cấu hình đo riêng cho từng máy; phần bổ sung cho `Makefile`, `plot.py`, `env_info.sh`, `README.md`. Phát hiện bản MPI bị treo khi ghi nhãn và vòng tính khoảng cách của bản tuần tự, bản MPI chưa được vector hóa.
- **Phần đã sử dụng:** Các tệp trên; bản sửa vài dòng trong `kmeans_mpi.c`.
- **Chỉnh sửa của nhóm:** Chọn cấu hình theo số lõi thật của từng máy; mỗi thành viên tự chạy phép đo trên máy của mình.
- **Kiểm chứng:** 144 mục kiểm thử; phép thử ép tải 100 lần; tái lập lỗi treo trước khi sửa và chạy lại sau khi sửa.
- **Commit liên quan:** `06fb08e`, `9e0ceb6`, `8cdec03`, `ca70146`, `3ab2b42`

### 5 - Bản tuần tự
- **Thời gian:** 13/12/2026
- **Người sử dụng:** Nguyễn Tuấn Trường
- **Công cụ, mô hình:** Claude Opus 5.5
- **Mục đích:** Vừa học vừa viết thuật toán Lloyd.
- **Tóm tắt prompt:** Hướng dẫn từng hàm từ đầu, giải thích thuật toán và cú pháp; sau đó viết nốt phần còn lại theo cách viết của thành viên.
- **Kết quả:** Lời giải thích và gợi ý cho từng hàm; mã vòng lặp chính, chế độ tách vòng lặp và hàm `main`.
- **Phần đã sử dụng:** Phần còn lại của `kmeans_run` và `main`.
- **Chỉnh sửa của nhóm:** Trường tự gõ `nearest`, `update_centroids` và phần đầu `kmeans_run`, khoảng 100 dòng.
- **Kiểm chứng:** 144 mục kiểm thử, trong đó có đối chiếu với scikit-learn.
- **Commit liên quan:** `fb42e25`, `e0f271d`, `36fde9d`

### 6 - Slide và tài liệu ôn tập
- **Thời gian:** 12–21/12/2026
- **Người sử dụng:** Nguyễn Tuấn Trường, Nguyễn Phúc Vinh
- **Công cụ, mô hình:** Claude Opus 5.5, Claude Sonnet 5.5
- **Mục đích:** Soạn slide và tài liệu ôn tập.
- **Tóm tắt prompt:** Dựng slide theo mẫu của trường; điền kết quả đo của hai máy; giải thích cách đọc biểu đồ.
- **Kết quả:** Slide, trang học và câu hỏi luyện tập.
- **Phần đã sử dụng:** Slide.
- **Chỉnh sửa của nhóm:** Chọn nội dung giữ lại, rút gọn, chia phần trình bày cho hai người.
- **Kiểm chứng:** Đối chiếu số trên slide với tệp CSV.
- **Commit liên quan:** Không nằm trong kho mã nguồn

### 7 - Báo cáo
- **Thời gian:** 26–28/12/2026
- **Người sử dụng:** Nguyễn Tuấn Trường, Nguyễn Phúc Vinh
- **Công cụ, mô hình:** Claude Opus 5.6
- **Mục đích:** Soạn bản nháp báo cáo và trình bày bằng LaTeX.
- **Tóm tắt prompt:** Viết bản nháp báo cáo từ mã nguồn, số đo và nội dung slide của nhóm; đối chiếu với yêu cầu của đề.
- **Kết quả:** Lời văn, bảng và biểu đồ sinh từ tệp CSV; phép kiểm rò rỉ bộ nhớ và treo tiến trình ở báo cáo, mục 5.1.3.
- **Phần đã sử dụng:** Bản nháp báo cáo.
- **Chỉnh sửa của nhóm:** Đọc, góp ý, rút gọn tài liệu tham khảo, bổ sung thông tin của nhóm.
- **Kiểm chứng:** Script đối chiếu 84 số trong lời văn với tệp CSV; tra lại nguồn của sáu tài liệu tham khảo.
- **Commit liên quan:** Không nằm trong kho mã nguồn

## Tuyên bố

Các số đo trong báo cáo do hai thành viên chạy chương trình trên máy của mình; AI không tạo số liệu. Nhóm chịu trách nhiệm về tính đúng đắn, bản quyền, số liệu thực nghiệm và mọi nội dung đã nộp.
