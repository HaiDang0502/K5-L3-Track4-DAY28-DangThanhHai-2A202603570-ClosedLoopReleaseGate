# Phản tư và khai báo sử dụng AI · Lab Day 28 (Buổi 13)

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Claude Code (mô hình Claude Opus 5.5, Anthropic) chạy trong VS Code.
- Mục đích sử dụng: Giải thích đề bài và các khái niệm (L2/ADE, shortcut, DAgger, quy tắc 3/N, Wilson, replay vs reactive); soạn nháp 5 câu dự đoán ở mục 1 cùng tôi trước khi chạy pipeline (sau khi tôi hỏi và thống nhất từng câu); viết code cho cả 5 checkpoint (`starter/replay.py`, `open_vs_closed.py`, `scenarios.py`, `diagnosis.py`, `release_gate.py`, gồm sửa B1–B4 và thiết kế `safe_policy_action`); soạn nháp mục 2–6 của `REPORT.md` từ các tệp `results/*.json`. Mọi số liệu trong báo cáo được lấy trực tiếp từ đầu ra `python run.py all` trên dữ liệu MSHV 2A202603570.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc quy tắc cổng bạn đã tự kiểm chứng bằng số đo / kiểm thử đơn vị (nếu AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  - **AI đã gợi ý sai ở dự đoán câu 5.** Bản nháp dự đoán (do AI đề xuất) nói L2 vòng hở của `PercMLP_plus` sẽ *tăng* so với `PercMLP` vì DAgger dạy nó phanh mạnh hơn người lái. Số đo thật cho kết quả ngược lại: ADE `PercMLP_plus` = 0,557 m < `PercMLP` = 0,863 m. Phát hiện bằng cách đối chiếu `results/cp2_open_vs_closed.json` với dự đoán, rồi đọc cách sinh cửa sổ log trong `data/generate.py`: 80 cửa sổ đều là cảnh êm (vật cản cách 2,5–4,6 m), nơi `PercMLP` tăng tốc áp sát tới khoảng hở 1,45 m còn `PercMLP_plus` giữ khoảng hở lớn hơn — nên dự đoán dựa trên "cú phanh khẩn cấp" đã sai. Tôi giữ nguyên dự đoán sai ở mục 1 và giải thích ở mục 6.
  - **Kiểm chứng chiều của Spearman** trong `rank_reversal_summary` bằng hai ví dụ tự tạo: hai bảng xếp hạng giống nhau → +1,0; ngược hoàn toàn → −1,0 kèm `winner_reversed = True`, xác nhận đã đảo đúng chiều "L2 nhỏ là tốt / score lớn là tốt".
  - **Kiểm chứng quy tắc 3/N (B3) bằng tính tay:** 1 − 0,05^(1/30) = 0,0950 ≈ 3/30, khớp `zero_crash_30_runs_pmax_95` = 0,095034.
  - **Kiểm thử:** `python run.py check CP0`–`CP5` đều ĐẠT; `python evaluate.py` trên fixture P1, P2 đạt 70/70 (điểm xem trước, chưa phải điểm chính thức trên H1–H5 / E1–E5).
  - **`safe_policy_action`** được thử trên một bộ stress tự dựng (420 lượt: đường ướt, trễ 0,15–0,4 s, nhiễu đo, rớt khung, người dừng đột ngột, hành lang dài, và tổ hợp các điều kiện). Kết quả: 0 va chạm ở mọi nhóm trừ nhóm tổ hợp khắc nghiệt nhất (1/60 lượt). Giới hạn đã biết: khi đường ướt + trễ ~0,3 s + người lao ra cách ≤ 1,2 m ở 1,9 m/s thì về vật lý không thể dừng kịp; chính sách xử lý bằng cách hạ tốc độ hành trình xuống 1,45 m/s khi `road_wet`.
