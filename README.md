# monoconv-lab — Tối ưu tập lồi monophonic có trọng số trên đồ thị chordal

Mô phỏng quy mô đồ chơi của bài báo **Zhang, Fang & Su, "Weighted
Monophonic-Convex Optimization on Chordal Graphs via Clique-Tree
Dynamic Programming"** (arXiv:2612.22162, nộp 14/12/2026).

Một tập đỉnh R là **lồi monophonic** nếu nó chứa mọi đỉnh của mọi đường
cảm sinh (induced path) giữa hai đỉnh của R. Cho đồ thị chordal H, tập
chỉ định A và trọng số đỉnh w, bài toán là tính **profile đầy đủ**

```
F(q) = max { w(R) : R lồi monophonic, |A ∩ R| = q }   cho mọi q.
```

Bài báo đưa ra DP chính xác trên clique tree có gốc, thời gian
O(2^β n³), trong đó β là kích thước biên lớn nhất — bằng số clique của
đồ thị con cảm sinh bởi các đỉnh không simplicial, và không phụ thuộc
clique tree hay cách chọn gốc. Ba ý tưởng then chốt: (i) trạng thái nén
biên chỉ giữ các đỉnh xuất hiện trong separator cha/con, đỉnh riêng
(private) được khử qua profile đếm theo số lượng Φ/Ψ; (ii) tối đa một
child có thể "active" nên profile các child gộp tuần tự bằng chập
max-plus mà không cần tiền tố–hậu tố; (iii) scalarization tuyến tính
F(q) + λq **không** khôi phục được profile — trên path trọng số đều,
gần như mọi mục của profile đều không được hỗ trợ (unsupported). Bài
toán quyết định cố định lực lượng là NP-complete ngay trên split graph.

## Cài đặt những gì

- **Kiểm tra lồi hai cách độc lập**: đặc trưng lân cận thành phần
  (Mệnh đề 2.1: N(C) là clique cho mọi thành phần C của H − R) và định
  nghĩa gốc liệt kê đường cảm sinh; bao đóng monophonic (closure) lặp
  sửa vi phạm, đếm số tập lồi.
- **Oracle** liệt kê 2ⁿ tập con tính profile chính xác.
- **Cấu trúc chordal**: maximum cardinality search, clique cực đại,
  clique tree (cây khung lớn nhất theo |giao|), đỉnh simplicial, tham
  số β theo cả hai công thức của bài báo.
- **DP không nén** (mục 2.2): trạng thái X ⊆ K_u + cờ active, gộp tuần
  tự Z/O (tất cả child inactive / đúng một child active), điều kiện
  tương thích child active X ⊆ S_i.
- **DP nén biên** (mục 2.4): trạng thái Y ⊆ B_u, profile đỉnh riêng
  Φ/Ψ dạng đóng, chiếu profile child theo chữ ký separator.
- **Phân tích scalarization**: mục được hỗ trợ (supported) qua kiểm tra
  dây cung của đồ thị profile, họ path của Mệnh đề 2.25, công thức đóng
  cho đồ thị đầy đủ (Mệnh đề 2.24).
- **Heuristic** cố khôi phục profile: greedy theo bao đóng và local
  search lật đỉnh theo từng q đích.

## Phát hiện chính (benchmark 15 bảng, ~50 giây)

- **Tái lập tuyệt đối bảng exhaustive của bài báo**: n = 1..5 có đúng
  894 đồ thị chordal có nhãn (1/2/8/61/822 theo n), 10.728 so sánh
  profile (4 lựa chọn A × 3 gán trọng số) và **0 lệch** so với oracle.
  Trên chordal ngẫu nhiên n=16, DP nhanh hơn oracle ~678 lần
  (0,012s so 7,97s cho 12 instance) và khoảng cách tăng theo 2ⁿ.
- **β là bất biến thật**: 150 đồ thị × 6 clique tree ngẫu nhiên (tie-
  breaking khác nhau), max |B_u| = β = ω(lõi không simplicial) trong
  cả 900/900 lần. β tách hẳn khỏi số clique ω: đồ thị đầy đủ K₁₀ có
  ω=10 nhưng β=0 (mọi đỉnh simplicial), path/cây β≤2, sao β=1, còn
  book graph (clique r đỉnh + các trang) β=r đúng như ví dụ bài báo.
- **Scalarization mù gần như toàn bộ profile trên path**: họ
  P_{ℓ+2} trọng số đều cho F(q)=q+1 (q<ℓ), F(ℓ)=ℓ+2, chỉ hai đầu mút
  được hỗ trợ — tỉ lệ bỏ sót 0,82 tại ℓ=10 và 0,98 tại ℓ=100. Đây
  không phải bệnh riêng của họ cực trị: trên instance ngẫu nhiên, tỉ
  lệ mục unsupported trung bình là 0,34 (path), 0,21 (cây), 0,20
  (book), 0,16 (split), 0,10 (chordal tổng quát) và chỉ đồ thị đầy đủ
  mới luôn lõm (concave 60/60; path chỉ 6/60). Quét λ dù mịn đến đâu
  cũng không thấy các mục đó.
- **Lemma một-child-active đúng tuyệt đối khi liệt kê**: 3.640 nghiệm
  từng phần khả thi tại các nút có ≥2 child, 608 nghiệm có child
  active, số child active đồng thời lớn nhất đúng bằng **1**, và điều
  kiện tương thích X ⊆ S_i không vi phạm lần nào — đây là chỗ DP tiết
  kiệm được hệ số tổ hợp khi gộp child.
- **Nén biên thắng lớn nhất khi nhiều đỉnh simplicial**: K₁₂ giảm
  57.344 → 14 trạng thái (4.096 lần, β=0), sao/book giảm 2 lần,
  chordal ngẫu nhiên n=30 giảm 1,88 lần, nhưng path chỉ 1,04 lần —
  trên path gần như mọi đỉnh đều nằm trên biên nên không có gì để nén.
- **Bức tường 2^β là thật và đo được**: book graph t=12 trang, tăng r
  từ 1 lên 12 (n chỉ 13→24) làm trạng thái tăng 384 → 1.277.952 và
  thời gian 0,001s → 1,28s, khoảng ×2,2 mỗi đơn vị β. Ngược lại khi β
  nhỏ, DP leo tới n=800 (chordal ngẫu nhiên, β=5) trong ~1 giây với
  ~1,96 triệu trạng thái — đúng thang O(2^β n³) của bài báo.
- **Heuristic không thay được profile chính xác**: greedy bao đóng chỉ
  chạm đúng 41–58% mục profile và bỏ trống hẳn nhiều q (path: 83/233
  mục không có nghiệm khả thi nào được ghi), local search tốt hơn
  (62–68% đúng) nhưng vẫn hụt trung bình 0,54–0,86 trọng số mỗi mục.
  Profile là vật thể toàn cục theo từng q, không phải một nghiệm đơn.
- **Tập lồi hiếm trên đồ thị thưa, dày trên đồ thị sao**: path n=10
  chỉ 56/1.024 tập lồi (đúng các khoảng + tập rỗng), lũy thừa path
  k=2 còn 64/1.024, trong khi sao có 522/1.024 và đồ thị đầy đủ
  256/256. Bao đóng của 3 đỉnh ngẫu nhiên phình ×2,88 trên path so
  ×1,43 trên chordal ngẫu nhiên; số hull (tập nhỏ nhất bao đóng thành
  toàn đồ thị) là 2 trên path nhưng 7/8 trên sao — lá sao không bao
  giờ bị ép vào bao đóng của lá khác.

## Chạy

```bash
python3 -m unittest discover -s tests -v     # 22 test
python3 benchmarks/bench_monoconv.py         # 15 bảng, ~50 giây
```

Không phụ thuộc thư viện ngoài; trọng số nguyên hoặc `Fraction` đều
chính xác (profile dùng `None` cho −∞).

## English summary

Toy-scale simulation of Zhang–Fang–Su (arXiv:2612.22162) on weighted
monophonic-convex optimization over chordal graphs. Implements the
component-neighbourhood convexity test (cross-checked against the
induced-path definition), a subset-enumeration oracle, maximal cliques
and clique trees, the boundary parameter β with its non-simplicial-core
characterisation, both the uncompressed (Section 2.2) and
boundary-compressed (Section 2.4) clique-tree DPs with the
unique-active-child Z/O aggregation, scalarization-support analysis,
and greedy/local-search heuristics. The exhaustive n ≤ 5 test
replicates the paper's Table 1 exactly (894 chordal graphs, 10,728
profile comparisons, zero mismatches); β is verified invariant over
random clique trees; on equal-weight paths scalarization misses 98% of
profile entries at ℓ=100 and 10–34% on random instances; the 2^β state
wall is measured on book graphs while β ≤ 5 instances scale to n=800
in about a second.
