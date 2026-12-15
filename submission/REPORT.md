# Báo cáo & Phiếu phát hành v2 · Lab Day 28 (Buổi 13)

- **MSHV:** 2A202603570
- **Họ và tên:** Đặng Thanh Hải
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Bộ nhận thức `det-v2` có độ trễ trung bình ~27 ms (nhỏ hơn ngân sách 33,3 ms ở 30 Hz). Khi phát lại theo thời gian thực trên cảnh đông người, tỷ lệ rớt khung có bằng 0 % không? | Không. 27 ms chỉ là trung bình; ở cảnh đông người số vật thể tăng làm độ trễ từng khung dao động và một phần khung vượt 33,3 ms (đuôi phân phối), các khung đó bị rớt. Phải xét theo từng khung / phân vị p95–p99, không xét theo trung bình. |
| 2 | Planner `EgoMLP` chỉ đọc lịch sử tốc độ 1,5 s qua của chính robot (không nhìn vật cản) sẽ xếp hạng cao hay thấp trên sai số L2 vòng hở? Và chuyện gì xảy ra khi cho tự cầm lái vòng kín? | Cao (L2 thấp). Vận tốc trong log biến đổi mượt nên "giữ tốc độ cũ" đã khớp quỹ đạo người lái; khi người lái phanh thì lịch sử vận tốc đã chứa sẵn tín hiệu giảm tốc nên EgoMLP chỉ việc bắt chước (shortcut, không nhìn vật cản). Vòng kín: không còn người lái phanh hộ, lịch sử vận tốc do chính nó tạo ra nên không bao giờ thấy tín hiệu phanh → giữ tốc độ, đâm vào vật cản, điểm vòng kín tụt mạnh (đảo ngược thứ hạng). |
| 3 | Nếu giữ nguyên chuyển động đã ghi của xe bám đuôi trong log (phát lại không phản ứng), planner an toàn phanh sớm trước người đi bộ sẽ gặp hiện tượng gì? | Bị "va chạm đuôi giả": xe phía sau phát lại đúng tốc độ đã ghi trong log nên không biết robot phanh sớm hơn người lái gốc, cứ thế đâm vào đuôi robot. Va chạm này do giới hạn của replay cứng chứ không phải lỗi planner; với tác nhân phản ứng (IDM) xe sau sẽ giảm tốc và va chạm biến mất. Nếu chỉ đánh giá bằng replay, planner càng phanh sớm (an toàn) càng bị phạt → loại nhầm planner an toàn. |
| 4 | Chạy thử 30 lượt đêm mưa không xảy ra va chạm nào (`0/30`): có đủ bằng chứng kết luận xác suất va chạm dưới 1 % ở mức tin cậy 95 % không? | Không đủ. 0/30 chỉ là "chưa thấy" va chạm. Theo quy tắc 3/N, cận trên 95 % của xác suất va chạm ≈ 3/30 = 10 % (Wilson ≈ 11 %), gấp ~10 lần ngưỡng 1 %; ngay cả khi p thật = 5 % vẫn có ~21 % khả năng thấy 0/30. Muốn khẳng định < 1 % cần khoảng ≥ 300 lượt liên tiếp không va chạm. |
| 5 | Khi huấn luyện bù dữ liệu vòng kín bằng thuật toán DAgger (`PercMLP_plus`), sai số L2 vòng hở so với nhật ký người lái sẽ giảm (tốt hơn) hay tăng (kém hơn) so với `PercMLP`? | Tăng (kém hơn). DAgger huấn luyện thêm trên các trạng thái mô hình tự gặp khi lái vòng kín (ca cắt ngang sát), dạy nó phanh sớm và mạnh (tới −2,35 m/s²) thay vì trần −0,68 m/s² học từ log êm. Hành vi an toàn này khác kiểu lái phanh nhẹ, phanh muộn của người lái trong log nên sai số L2 so với log tăng, dù điểm vòng kín tốt hơn hẳn → thêm một ví dụ đảo ngược thứ hạng, L2 vòng hở không đo được an toàn. |

## 2. Phát lại nhật ký và kiểm toán lát cắt (CP1 · Chặng 1 của Phiếu phát hành)

- Trường còn thiếu trong thẻ kê khai lỗi (`incomplete_manifest`): `model_sha256` — hậu quả nếu thiếu trường này: không biết chính xác trọng số mô hình nào đã sinh ra kết quả, nên không thể tái lập lần chạy, không truy vết được khi có sự cố và không chứng minh được bản được phát hành chính là bản đã kiểm định → bằng chứng không dùng được cho cổng phát hành (R1).
- Độ trễ trung bình của `det-v2` = 26,79 ms (v1: 18,63 ms), nhưng tỷ lệ rớt khung thời gian thực `v2_frame_drop_rate` = 0,1267 (12,7 % số khung vượt 33,3 ms; v1 = 0 %).
- Lát cắt bị suy giảm trên `det-v2`: `day_occluded` (mức thay đổi Recall = −0,064). Trong khi đó `night_rain` tăng +0,475 và trung bình các lát tăng +0,1265 — con số trung bình che mất lát cắt bị tụt.
- Kiểm tra tái lập: chạy lại trên GPU lệch tối đa 4·10⁻⁵ (trong dung sai 1e-4); bản lỗi thứ tự thông điệp lệch tới 0,22 (2,7 % phần tử) → bị phát hiện.

## 3. Vòng hở so với Vòng kín (CP2 · Chặng 2)

- Hạng 1 vòng hở (L2 thấp nhất): `EgoMLP` (`ADE` = 0,031 m) · Hạng 1 vòng kín: `PercMLP_plus` (`score` = 1,00; `SafeRule` sát sau với 0,99).
- Bảng đầy đủ — vòng hở (ADE tăng dần): `EgoMLP` 0,031 → `ConstVel` 0,252 → `SafeRule` 0,391 → `PercMLP_plus` 0,557 → `PercMLP` 0,863 m. Vòng kín (score giảm dần, tỷ lệ va chạm): `PercMLP_plus` 1,00 (0 %) → `SafeRule` 0,99 (0 %) → `EgoMLP` 0,77 (8,3 %) → `PercMLP` 0,67 (18,3 %) → `ConstVel` 0,00 (100 %).
- Hệ số tương quan hạng Spearman `spearman_goodness_corr` = −0,20. Giải thích cơ chế shortcut của `EgoMLP` và lệch phân phối trạng thái (*covariate shift*) của `PercMLP` (đối chiếu `results/fig_cp2_open_vs_closed.png`): `EgoMLP` chỉ đọc đà vận tốc của chính robot. Người lái trong log giữ đà mượt và giảm tốc nhẹ, nên "giữ đà như cũ" khớp gần như hoàn hảo (ADE 3 cm) mà không cần nhìn vật cản — đó là shortcut. Khi tự lái, không còn người lái "phanh hộ" để lịch sử vận tốc mang tín hiệu giảm tốc; nó chỉ giảm tốc đều theo thói quen nên tránh được phần lớn ca nhưng vẫn đâm 8,3 % số lượt — hạng 1 vòng hở rơi xuống hạng 3 vòng kín. `PercMLP` học bắt chước từ log êm nên có trần phanh −0,68 m/s²; ở các ca cắt ngang sát (trạng thái gần như không có trong log — covariate shift) nó không thể dừng kịp (quãng phanh ở 1,85 m/s ≈ 2,5 m) → 18,3 % va chạm. Hai bảng xếp hạng tương quan âm: điểm trên log không dự báo được an toàn khi lái thật.

## 4. Kịch bản và Tác nhân phản ứng (CP3 · Chặng 4–5)

- Số va chạm đuôi giả được loại bỏ khi chuyển từ `replay` sang `reactive`: 60 lượt (`SafeRule`: replay 60/60 lượt đều bị đâm đuôi → reactive 0/60).
- Độ bao phủ miền vận hành của 90 đoạn log tự nhiên: 9 / 20 ô (`coverage_ratio` = 0,45); 11 ô còn trống phải dựng bằng mô phỏng.
- Tỷ lệ ô va chạm trên lưới cắt ngang 30 biến thể: `PercMLP` = 1,00 (30/30 ô, không có khoảng hở an toàn nào trong lưới 1,4–3,4 m ở mọi mức trễ 0–300 ms) so với `PercMLP_plus` = 0,00 (an toàn từ 1,4 m ở mọi mức trễ) (`results/fig_cp3_cutin_grid.png`).
- `SafeRule` ở chế độ reactive có TTC nhỏ nhất ở phân vị 10 % = 1,62 s.

## 5. Thống kê Wilson, Oracle Substitution và Cổng phát hành (CP4–CP5 · Chặng 3, 6 và 7)

- Khoảng tin cậy Wilson 95 % trên 60 kịch bản ghép cặp: `v1` = [0,739; 0,919] (51/60 = 85 %), `v2_monolith` = [0,409; 0,654] (32/60 = 53,3 %), `v2_staged_patch` = [0,911; 0,997] (59/60 = 98,3 %); khoảng **Scene-Cluster Bootstrap 95 %** của `v2_staged_patch` = [0,95; 1,00]; số cặp bất đồng (`discordant_pairs`) = 10 (v2 cứu được 9 ca, làm hỏng 1 ca so với v1; `net_gain_rate` = +0,133).
- Cận trên xác suất va chạm khi 0/30 lượt lỗi (`rule_of_three_upper_bound`) = 0,0950 (≈ 9,5 %, xấp xỉ 3/30).
- Kết quả **Oracle Substitution** trên dữ liệu MSHV của bạn: nút thắt số 1 là khối `perception` (mức tăng thành công +0,317, từ 0,533 lên 0,850). Các khối khác: `planner` +0,067, `delay` −0,033 (đưa độ trễ nhận diện về 0 không giúp gì).
- Tham số **lá chắn an toàn (`tune_safety_shield`)** bọc `PercMLP`: `shield_ttc_s` = 1,1 s, `shield_brake` = 1,6 m/s² → tỷ lệ va chạm trên 36 kịch bản kiểm tra tách riêng (*held-out*) giảm xuống 0 % (đối chiếu: `PercMLP` không lá chắn va chạm 18,3 % trên toàn bộ 60 kịch bản ở CP2) (điểm vòng kín = 1,00). `shield_brake` = 1,6 được chọn vì không gây `hard_brake` mà vẫn đủ ngăn va chạm.
- **Quyết định cuối cùng của Cổng phát hành 6 quy tắc (`results/release_sheet.json`):**
  - `v2_monolith`: quyết định = ROLLBACK (tỷ lệ ô va chạm 1,00 > ngưỡng rollback 0,40), các quy tắc bị chặn = R2_realtime_latency, R3_slice_non_regression, R4_closed_loop_wilson, R5_scenario_grid_safety, R6_latency_robustness.
  - `v2_dagger_only`: quyết định = HOLD, các quy tắc bị chặn = R2_realtime_latency, R3_slice_non_regression, R4_closed_loop_wilson (cận dưới Wilson 0,474 < 0,80), R6_latency_robustness (0,60 < 0,72).
  - `v2_staged_patch`: quyết định = PROMOTE, các quy tắc bị chặn = không có (rớt khung 0,5 %, lát cắt tệ nhất −0,005, Wilson thấp 0,911, lưới 0 %, trễ +200 ms vẫn 98,3 %).
  - Phương án được chọn triển khai `selected_candidate` = `v2_staged_patch` (`action` = PROMOTE).
- Đường cong `latency_stress_curve` trong `results/cp5_release_gate.json` (thành công của `v1`, `v2` chưa vá và `v2` đã vá ở `0 / 100 / 200 ms`) bạn đo được là: `v1` = 0,85 / 0,85 / 0,85; `v2` chưa vá = 0,60 / 0,60 / 0,60; `v2` đã vá = 0,983 / 0,983 / 0,983 (`v2_unpatched_drop_0_to_200ms` = 0). Đường cong này phẳng hay có tụt, và vì sao (gợi ý: so với độ trễ nhận diện và việc bỏ sót vật cản)? Phẳng hoàn toàn. Các lượt thất bại đến từ bộ nhận thức — bỏ sót vật cản hoặc phát hiện trễ (`det_detect_delay`) — chứ không phải từ độ trễ truyền lệnh. Ca nào nhận thức bỏ sót thì trễ 0 ms vẫn hỏng; ca nào nhận thức thấy kịp thì 200 ms trễ thêm vẫn nằm trong biên an toàn của planner (lưới CP3 cho thấy `PercMLP_plus` vẫn an toàn từ 1,4 m tới 300 ms). Điều này khớp với Oracle: `delay` gần như không đóng góp (−0,033), còn `perception` là nút thắt. Quy tắc `R6` đạt có đủ để kết luận hệ thống chịu được độ trễ lớn hơn không? Không. R6 ở đây đạt một cách tầm thường; nó chỉ chứng minh +200 ms không làm tụt trên đúng 60 kịch bản này (v_init ≈ 1,85 m/s, khoảng hở ≥ 1,4 m, đường khô). Nó không nói gì về trễ > 300 ms, khoảng hở < 1,4 m, tốc độ cao hơn hay mặt đường ướt (phanh yếu) — nơi biên an toàn co lại nhanh.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã sửa ở đâu và nếu để sót sẽ làm sai lệch phiếu phát hành thế nào? **B1** (`replay.realtime_drop_rate`): gộp trung bình trước khi so ngưỡng → báo rớt khung 0 % thay vì 12,7 %, R2 đạt sai và `det-v2` lọt cổng thời gian thực. **B2** (`open_vs_closed.closed_loop_score`): va chạm chỉ trừ 0,25 thay vì nhân 0 → planner hay đâm (`EgoMLP`, `PercMLP`) được điểm vòng kín cao giả, che mất đảo ngược thứ hạng. **B3** (`diagnosis.rule_of_three_upper_bound`): trả 0 → kết luận "0/30 lượt = rủi ro 0 %" thay vì cận trên 9,5 %. **B4** (`release_gate.stress_degradation_drop`): ngược dấu → tụt hiệu năng dưới áp lực trễ hiện thành số âm (trông như cải thiện), làm sai đánh giá độ bền trễ.

## 6. Đối chiếu dự đoán, giải thích và lộ trình khắc phục

### 6.1. Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn)

| # | Dự đoán | Kết quả đo được | Đánh giá |
|---|---|---|---|
| 1 | Rớt khung không bằng 0 % | Trễ trung bình 26,79 ms nhưng **12,7 %** khung vẫn bị rớt | Đúng |
| 2 | `EgoMLP` hạng cao trên log, đâm khi tự lái | Hạng 1 trên log (ADE 0,031 m), xuống **hạng 3** khi tự lái, va chạm **8,3 %** | Đúng một phần |
| 3 | Replay cứng gây va chạm đuôi giả | `SafeRule` bị đâm đuôi **60/60** lượt ở replay, **0/60** ở reactive | Đúng |
| 4 | 0/30 lượt chưa đủ chứng minh < 1 % | Cận trên 95 % = **9,5 %** | Đúng |
| 5 | DAgger làm L2 vòng hở **tăng** | L2 lại **giảm**: `PercMLP_plus` 0,557 m < `PercMLP` 0,863 m | Sai |

**Vì sao câu 2 chỉ đúng một phần?** Tôi nghĩ `EgoMLP` sẽ đâm rất nhiều vì nó không nhìn thấy vật cản. Thực tế nó chỉ đâm 8,3 %. Lý do: công thức của nó luôn tự giảm tốc nhẹ (thói quen học từ log), nên tới lúc người đi bộ lao ra thì robot thường đã đi chậm. Nhưng 8,3 % vẫn là quá nguy hiểm, nên kết luận "điểm trên log đẹp không có nghĩa là lái an toàn" vẫn đúng.

**Vì sao câu 5 sai?** Tôi tưởng điểm khác nhau giữa hai mô hình nằm ở cú phanh gấp. Nhưng khi xem cách sinh dữ liệu, 80 đoạn log dùng để chấm vòng hở **toàn là cảnh êm**: vật cản ở xa (2,5–4,6 m) và đang đi. Trong cảnh êm:
- `PercMLP` muốn bám sát vật cản tới 1,45 m nên **tăng tốc**, lệch xa người lái thật (người chỉ trôi chậm), dẫn tới sai số lớn.
- `PercMLP_plus` giữ khoảng cách xa hơn nên **ít tăng tốc** và gần người lái hơn, dẫn tới sai số nhỏ hơn.

Bài học vẫn giữ nguyên: `PercMLP_plus` chỉ **hạng 4/5** trên log nhưng **hạng 1** khi tự lái. Thứ hạng trên log không nói lên độ an toàn.

### 6.2. Giải thích vì sao phát lại cứng (`replay`) có thể loại nhầm cả planner an toàn, và giới hạn lực phanh của `PercMLP` ảnh hưởng thế nào đến kết quả

**Replay cứng loại nhầm planner an toàn.** Ở chế độ replay, xe đẩy phía sau chỉ chạy lại đúng tốc độ đã ghi trong log, giống một đoạn phim quay sẵn. Khi robot phanh sớm hơn người lái gốc để tránh người đi bộ, xe phía sau **không biết** và đâm vào đuôi robot.
- Kết quả: `SafeRule`, planner an toàn nhất, bị tính **60/60** va chạm.
- Nghĩa là: planner càng cẩn thận thì càng bị phạt, còn planner liều lại trông có vẻ tốt.
- Khi cho xe phía sau biết phanh (reactive), số va chạm về **0**. Vậy cả 60 va chạm đều là **giả**, do cách mô phỏng chứ không phải lỗi của planner.

**Trần phanh của `PercMLP`.** `PercMLP` học từ log lái êm, nơi người lái hầu như không bao giờ phanh mạnh, nên nó chỉ biết phanh tối đa **−0,68 m/s²**.
- Ở tốc độ 1,85 m/s, robot cần khoảng **2,5 m** mới dừng được, chưa tính quãng đi thêm trong thời gian trễ.
- Vì vậy trên lưới thử nghiệm (người lao ra cách 1,4–3,4 m), `PercMLP` đâm ở **cả 30/30 ô**.
- Đây là lỗi **không đủ lực phanh**, không phải lỗi độ trễ. Sau khi huấn luyện thêm bằng DAgger, `PercMLP_plus` phanh được tới −2,35 m/s² và **không đâm ô nào**.

### 6.3. Giải thích vì sao 90 đoạn log tự nhiên chỉ phủ chưa tới nửa miền vận hành, và ý nghĩa của số cặp bất đồng (`discordant_pairs`)

**Vì sao 90 đoạn log chỉ phủ 9/20 ô (45 %)?** Miền vận hành được chia thành lưới 20 ô theo khoảng hở × tốc độ. Log tự nhiên ghi lại những gì **thường xảy ra**, tức các tình huống bình thường, nên 90 đoạn log dồn hết vào 9 ô. Các ô nguy hiểm (người lao ra rất gần, robot chạy nhanh) hiếm khi xảy ra nên **không có đoạn log nào**. Trên dữ liệu của tôi, mọi ô có khoảng hở dưới 3,4 m và mọi ô có tốc độ trên 2 m/s đều trống, đúng là vùng nguy hiểm nhất. Muốn kiểm tra các ô này thì phải **tự dựng kịch bản bằng mô phỏng**, không thể chờ log.

**Ý nghĩa của 10 cặp bất đồng.** Chạy v1 và v2 trên **cùng 60 kịch bản** rồi so từng cặp:

| | v2 đạt | v2 trượt |
|---|---|---|
| **v1 đạt** | 50 | **1** |
| **v1 trượt** | **9** | 0 |

- 50 cặp cả hai cùng đạt **không cho biết bản nào tốt hơn**.
- Thông tin thật nằm ở **10 cặp bất đồng**: v2 cứu được 9 ca mà v1 hỏng, nhưng làm hỏng 1 ca mà v1 đạt.
- Vì kết luận "v2 tốt hơn" chỉ dựa trên 10 ca này, phải **mở log xem từng ca**, đặc biệt ca v2 làm hỏng, vì đó là lỗi mới mà v2 mang vào.

### 6.4. Lộ trình khắc phục đề xuất trước lần phát hành tiếp theo (cần thu thêm dữ liệu lát cắt nào, chạy thử song song ở chế độ bóng *shadow mode* ra sao, và khi nào mới cần lo về độ trễ truyền lệnh)

**Bước 1: Thu thêm dữ liệu.** Oracle cho thấy nút thắt là **bộ nhận thức**, nên ưu tiên:
- Cảnh **góc tường che khuất ban ngày** (`day_occluded`), nơi Recall bị tụt 6,4 điểm.
- Cảnh **đông người**, nơi độ trễ từng khung vượt 33,3 ms.
- Dựng mô phỏng cho **11 ô còn trống**, nhất là người lao ra gần (dưới 1,8 m) khi robot chạy nhanh (trên 1,6 m/s).

**Bước 2: Tăng tốc bộ nhận thức.** Tối ưu `det-v2` để gần như mọi khung (p99) xử lý xong dưới 33,3 ms. Bản `v2_staged_patch` đã làm được: chỉ rớt 0,5 % khung.

**Bước 3: Chạy bóng (shadow mode) khoảng 2 tuần.**
- Cài v2 lên cả 20 robot nhưng **v1 vẫn cầm lái**; v2 chỉ tính toán và ghi lại.
- Ghi lại mọi lần v2 ra lệnh khác v1 quá nhiều (lệch hơn 0,5 m/s²) hoặc v2 định đi sát vật cản (TTC dưới 1 s).
- Xem lại từng ca. Nếu v2 không nguy hiểm hơn v1, mới cho v2 lái thật trên 2 robot, rồi 5, rồi 20, kèm điều kiện tự động quay về v1 khi có sự cố.

**Bước 4: Khi nào mới cần lo về độ trễ truyền lệnh?** Hiện tại **chưa cần**. Thêm 200 ms trễ không làm thay đổi kết quả, và lưới CP3 cho thấy `PercMLP_plus` vẫn an toàn tới 300 ms. Chỉ cần lo khi:
- độ trễ thực đo vượt khoảng **300 ms**;
- robot được cho **chạy nhanh hơn**;
- người có thể lao ra **gần hơn 1,4 m**;
- **đường ướt** làm phanh yếu đi.

Khi đó phải mở rộng phép thử độ trễ ra các điều kiện này trước khi tin quy tắc R6.
