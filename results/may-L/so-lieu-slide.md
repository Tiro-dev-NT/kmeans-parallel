# Số cho slide · may-L (lõi vật lý = 6)

## A1 · tích vô hướng (slide 45, HD mục 4)
- Băng thông lớn nhất: **176,2 GB/s** (dot_mpi-mpi, N = 1000000, p = 12).
- dot_omp-reduction, N = 1000000: speedup lớn nhất 3,14×; tăng dưới 5 % sau p = 4.
- dot_omp-reduction, N = 10000000: speedup lớn nhất 1,48×; tăng dưới 5 % sau p = 4.
- dot_omp-reduction, N = 100000000: speedup lớn nhất 1,53×; tăng dưới 5 % sau p = 2.

## E1 · strong scaling (slide 46, HD mục 5/6; phụ lục B)
N = 10 000 000
| bản | speedup lớn nhất | ở p | E tại p = 6 | speedup p = 6 → p lớn nhất |
|---|---|---|---|---|
| mpi | 5,99× | 12 | 73 % | +37 % (p = 12) |
| omp-atomic | 1,82× | 12 | 22 % | +37 % (p = 12) |
| omp-local | 6,14× | 12 | 66 % | +54 % (p = 12) |
| omp-reduction | 6,08× | 12 | 66 % | +44 % (p = 16) |

**Nhanh nhất:** omp-local ở p = 12, speedup 6,14×.
- mpi: efficiency tụt dưới 70 % từ p = 12.
- omp-atomic: efficiency tụt dưới 70 % từ p = 2.
- omp-local: efficiency tụt dưới 70 % từ p = 6.
- omp-reduction: efficiency tụt dưới 70 % từ p = 6.

## E2 · theo K (slide 47, HD mục 7)
| bản | K = 4 | K = 16 | K = 64 | t(Kmax)/t(Kmin) |
|---|---|---|---|---|
| mpi | 0,271 s | 0,782 s | 2,549 s | 9,4× |
| omp-atomic | 3,829 s | 2,193 s | 3,546 s | 0,9× |
| omp-critical | 5,547 s | 5,540 s | 4,048 s | 0,7× |
| omp-local | 0,268 s | 0,818 s | 2,890 s | 10,8× |
| omp-reduction | 0,251 s | 0,813 s | 2,787 s | 11,1× |

**Chậm nhất ở K = 4:** omp-critical (5,547 s).

## E3 · theo D (slide 47, HD mục 8)
- mpi: D = 2 → 3,69×, D = 16 → 3,62×, D = 64 → 3,48×
- omp-reduction: D = 2 → 3,52×, D = 16 → 3,45×, D = 64 → 3,63×

## E4 · dữ liệu lệch (slide 48, HD mục 9)
- omp-atomic, K = 4: lệch so với đều +107 %
- omp-atomic, K = 16: lệch so với đều +59 %
- omp-local, K = 4: lệch so với đều -0 %
- omp-local, K = 16: lệch so với đều -2 %
- omp-reduction, K = 4: lệch so với đều +1 %
- omp-reduction, K = 16: lệch so với đều +0 %

## E5 · false sharing (slide 48, HD mục 10)
- p = 2: local-nopad chậm hơn local +52 % (0,790 s so với 0,519 s)
- p = 4: local-nopad chậm hơn local +24 % (0,437 s so với 0,353 s)
- p = 6: local-nopad chậm hơn local +22 % (0,320 s so với 0,261 s)
- p = 12: local-nopad chậm hơn local +6 % (0,246 s so với 0,232 s)

## E6 · weak scaling (slide 49, HD mục 11)
- mpi: p = 1 → 2,292 s (E_weak 100 %), p = 2 → 2,804 s (E_weak 82 %), p = 4 → 3,699 s (E_weak 62 %), p = 6 → 4,057 s (E_weak 56 %), p = 12 → 6,644 s (E_weak 35 %)
- omp-reduction: p = 1 → 2,891 s (E_weak 100 %), p = 2 → 3,321 s (E_weak 87 %), p = 4 → 3,989 s (E_weak 72 %), p = 6 → 4,203 s (E_weak 69 %), p = 12 → 5,626 s (E_weak 51 %)

## E7 · hội tụ (slide 50, HD mục 13)
- kmeans++: số vòng (trung vị các seed) 2, SSE 399940,4, ARI 1,000
- random: số vòng (trung vị các seed) 100, SSE 32050710,2, ARI 0,734

## E8 · từng pha (slide 49, HD mục 12; Amdahl slide 13)
- mpi p = 6: tổng 2,553 s; io 58 %, init 12 %, assign 22 %, update 2 %, comm 7 %
- omp-reduction p = 6: tổng 2,625 s; io 53 %, init 11 %, assign 31 %, update 5 %, comm 0 %
- seq p = 1: tổng 4,592 s; io 30 %, init 6 %, assign 60 %, update 4 %, comm 0 %

**Amdahl (ký hiệu của thầy, f = phần tuần tự):** phần song song hoá được ≈ 65,0 % ⇒ f ≈ 0,350; giới hạn Sp ≤ 1/f ≈ 2,9×.
