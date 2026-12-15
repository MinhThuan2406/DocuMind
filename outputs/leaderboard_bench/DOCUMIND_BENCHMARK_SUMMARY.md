# DocuMind · Đối chiếu leaderboard

Cập nhật ngày 15/12/2026. Các bảng dùng kết quả chấm lại 7,371 tài liệu với cấu hình P2 của PaddleOCR-VL-1.8 và scorer chính thức của từng benchmark. Các liên kết đến báo cáo DocuMind trỏ tới tệp lưu trên máy local. Vị trí tham chiếu được tính bằng cách thêm điểm local vào bảng của từng dự án và sắp xếp theo Overall giảm dần. DocuMind chưa có thứ hạng chính thức trên các bảng này.

Các bảng dưới đây trích ba vị trí đầu và tối đa hai vị trí liền kề mỗi phía của DocuMind. Điểm càng cao càng tốt, ngoại trừ các cột có dấu ↓.

## OmniDocBench v1.6_full

**96.91 · Đồng hạng tham chiếu 6/44** theo [leaderboard của dự án](https://github.com/opendatalab/OmniDocBench#end-to-end-evaluation). [DocuMind](p2local/final/omni/scores/omni/results/dm5041d025dddb_quick_match_run_summary.json) dùng PP-DocLayoutV4 và PaddleOCR-VL-1.8 trên 1,651 trang, thấp hơn 0.52 điểm so với PaddleOCR-VL-1.8 do nhóm phát triển công bố. Điểm DocuMind là 96.9069. Khi làm tròn đến hai chữ số thập phân theo leaderboard, DocuMind và TeleOCR cùng đạt 96.91.

| Vị trí | Hệ thống | Overall ↑ | Text Edit ↓ | Formula CDM | Table TEDS | Reading Order Edit ↓ |
|---:|---|---:|---:|---:|---:|---:|
| 1 | PaddleOCR-VL-1.8 | 97.43 | 0.02590 | 98.25 | 96.63 | 0.11290 |
| 2 | Ki-OCR | 97.27 | 0.02410 | 97.59 | 96.64 | 0.12030 |
| 3 | Sangfor-OCR | 97.12 | 0.02880 | 98.59 | 95.65 | 0.11740 |
| 5 | OXR-1.0 | 97.03 | 0.02440 | 96.93 | 96.61 | 0.12160 |
| 6 | TeleOCR | 96.91 | 0.02670 | 96.59 | 96.82 | 0.11840 |
| **6** | **DocuMind** | **96.91** | **0.03168** | **98.13** | **95.76** | **0.12092** |
| 8 | OvisOCR3 | 96.69 | 0.02585 | 97.66 | 94.99 | 0.11329 |
| 9 | OvisOCR2 | 96.47 | 0.02650 | 97.49 | 94.58 | 0.11200 |

## olmOCR-Bench

**82.8 · Vị trí tham chiếu 2/10** theo [leaderboard của dự án](https://github.com/allenai/olmocr#benchmark). [DocuMind](p2local/final/olm/scores/olm/score.log) đạt 82.8% trên 1,403 PDF và 8,413 bài kiểm tra. Khoảng tin cậy 95% là 81.9–83.7%. Các cột điểm tính theo %.

| Vị trí | Hệ thống | Overall ↑ | arXiv | Toán scan cũ | Bảng | Scan cũ | Đầu/cuối trang | Nhiều cột | Chữ nhỏ | Base |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Chandra OCR 0.1.0 | 83.1 | 82.2 | 80.3 | 88.0 | 50.4 | 90.8 | 81.2 | 92.3 | 99.9 |
| **2** | **DocuMind** | **82.8** | **83.8** | **76.4** | **89.7** | **50.8** | **90.5** | **81.0** | **90.7** | **99.5** |
| 3 | Infinity-Parser 7B | 82.5 | 84.4 | 83.8 | 85.0 | 47.9 | 88.7 | 84.2 | 86.4 | 99.8 |
| 4 | olmOCR v0.4.0 | 82.4 | 83.0 | 82.3 | 84.9 | 47.7 | 96.1 | 83.7 | 81.9 | 99.7 |

## ParseBench v2

**79.11 · Vị trí tham chiếu 19/68** theo [leaderboard của dự án](https://github.com/run-llama/ParseBench/blob/main/leaderboard-v2.csv). [DocuMind](p2local/final/parse/scores/parse/results/_next_score.json) được chấm trên 4,317 tài liệu thuộc 13 nhóm. Chỉ nhóm [Charts](p2local/final/parse/scores/parse/results/charts/_evaluation_report.md) dùng lại kết quả Claude Haiku 5.5 đã lưu từ OpenRouter.

| Vị trí | Hệ thống | Overall ↑ | Text | Formatting | Tables | Charts | Visual Grounding | Forms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | LlamaParse (Agentic Plus) | 92.22 | 90.92 | 94.47 | 94.88 | 94.00 | 91.12 | 87.92 |
| 2 | LlamaParse (Agentic) | 88.64 | 90.16 | 93.72 | 91.65 | 77.46 | 90.30 | 88.53 |
| 3 | Reducto (r-1) | 88.30 | 88.88 | 92.69 | 91.08 | 78.65 | 92.82 | 85.69 |
| 17 | KDL-Frontier-Parser-nano-v2 | 80.32 | 80.37 | 84.59 | 80.57 | 73.34 | 87.45 | 75.58 |
| 18 | GPT-6.2 sol (low) | 79.56 | 91.00 | 90.27 | 93.89 | 63.52 | 52.99 | 85.72 |
| **19** | **DocuMind** | **79.11** | **70.19** | **77.11** | **82.48** | **84.62** | **84.33** | **75.94** |
| 20 | Chandra 2 | 78.90 | 77.30 | 88.83 | 85.63 | 62.49 | 78.46 | 80.69 |
| 21 | GPT-5.6 terra (low) | 78.67 | 81.29 | 87.88 | 79.66 | 76.28 | 64.62 | 82.29 |
