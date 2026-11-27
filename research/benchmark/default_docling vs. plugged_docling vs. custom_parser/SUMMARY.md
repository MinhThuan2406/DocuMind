# Tổng hợp Benchmark End-to-End: `default_docling` vs. `plugged_docling` vs. `custom_parser`

* **Dataset:**
  * **OmniDocBench EN** (`755` trang tiếng Anh; `747` trang OCR, `719` trang Reading Order, `243` bảng).
  * **OmniDocBench JASyn** (`518` trang tiếng Nhật gồm `442` trang viết ngang & `76` trang viết dọc; `406` bảng).
* **Môi trường chạy:**
  * Kaggle `2× NVIDIA Tesla T4` (15 GB VRAM/GPU), chạy song song 2 worker (1 GPU/worker) cho `default_docling`, `plugged_docling`, và `custom_parser` (tập **EN**).
  * Riêng `custom_parser` trên tập **JASyn**: chạy trên Colab `1× NVIDIA Tesla T4` (1 worker, 1 GPU).
* **Chi tiết thực nghiệm:** [OmniDocBench EN/evaluation.ipynb](OmniDocBench%20EN/evaluation.ipynb) | [OmniDocBench JASyn/evaluation.ipynb](OmniDocBench%20JASyn/evaluation.ipynb)

---

## 1. Định nghĩa các Metric

1. **Layout Detection:**
   * **`F1@0.50`:** Trung bình điều hòa giữa Precision và Recall tại ngưỡng `IoU ≥ 0.50` *(càng cao càng tốt)*.
   * **`mAP@0.50:0.95`:** Độ chính xác trung bình trên tất cả các lớp nhãn qua 10 ngưỡng `IoU` từ `0.50` đến `0.95` *(càng cao càng tốt)*.
2. **Text / OCR:**
   * **`NED` *(Normalized Edit Distance)*:** `Levenshtein(pred, gt) / max(|pred|, |gt|)` *(càng thấp càng tốt)*.
   * **`Similarity` *(`1 - NED`)*:** Độ tương đồng ký tự theo phần trăm `(1 - NED) × 100%` *(càng cao càng tốt)*.
   * **`Micro CER`:** Tỷ lệ lỗi ký tự tổng trên toàn tập `∑ Levenshtein / ∑ |gt| × 100%` *(càng thấp càng tốt)*.
3. **Reading Order:**
   * **`Block Match %`:** Tỷ lệ khối văn bản đáp án khớp được 1-1 với dự đoán (`IoU ≥ 0.10`) để tính thứ tự đọc *(càng cao càng tốt)*.
   * **`Kendall's Tau (τ)`:** Hệ số tương quan thứ tự trong `[-1, 1]` tính trên các khối khớp được *(càng gần `1.0` càng đúng thứ tự)*.
   * **`NID` *(Normalized Indel Distance)*:** `1 - LIS(ranks) / k` trong `[0, 1]` *(càng gần `0.0` càng tốt)*.
4. **Table Structure:**
   * **`Match %`:** Tỷ lệ bảng đáp án được khoanh trúng (`IoU ≥ 0.10`).
   * **`TEDS` / `TEDS-Struct`:** Độ tương đồng cây HTML bảng (exact 3-level Zhang-Shasha) trên cả nội dung + cấu trúc (`TEDS`) và thuần cấu trúc hàng/cột/gộp ô (`TEDS-Struct`). `All` tính toàn bộ bảng (bảng bỏ sót = `0%`); `Matched` chỉ tính trên các bảng khớp được.
5. **Hiệu năng hệ thống:**
   * **`Avg s/trang`:** Thời gian xử lý trung bình mỗi trang trên 1 GPU worker *(càng thấp càng tốt)*.
   * **`Wall s/trang`:** Thời gian thực tế mỗi trang khi chạy song song 2 GPU *(càng thấp càng tốt)*.
   * **`Peak RAM` / `Peak VRAM`:** Mức bộ nhớ RAM đỉnh trên mỗi worker (`MB`) và VRAM đỉnh trên mỗi GPU (`MB`).

---

## 2. Model & Cách tiếp cận của từng Pipeline

| Thành phần | `default_docling` | `plugged_docling` | `custom_parser` |
| :--- | :--- | :--- | :--- |
| **Cách tiếp cận** | Pipeline chuẩn của Docling (hybrid text + OCR `OcrMode.DEFAULT`, fixed `scale=2.0`) | Docling gắn 3 plugin đã chọn qua benchmark (`OcrMode.DEFAULT` + Dynamic Image Scaling) | Pipeline độc lập ưu tiên `pdfplumber` (CPU) cho digital PDF, gọi ONNX cho layout/OCR/bảng không kẻ |
| **Layout Detection** | `docling-layout-heron` | `DocLayout-YOLO` | `DocLayout-YOLO` (JASyn) / `heron-onnx` (EN) + heuristic (`V1AnchorGrouper`, `semantic_layout="always"`) |
| **Text / OCR** | `pypdfium2` + `EasyOCR` (`lang=["ja","en"]`) | `pypdfium2` + `RapidOCR PP-OCRv6_medium` (`lang=["ch"]`, ONNX GPU) | `pdfplumber` + `RapidOCR` (ONNX GPU; `composed-dynamic` + `PP-OCRv6_medium`, `ocr_lang="ja"` trên JASyn; `rapidocr-onnx`, `ocr_lang=None` trên EN) |
| **Reading Order** | Bộ `ReadingOrderModel` mặc định của Docling | Bộ `ReadingOrderModel` mặc định của Docling | Thuật toán hình học `xy_cut_order` |
| **Table Structure** | `TableFormer ACCURATE` | `RapidTable — UniTable` (PyTorch GPU, `use_ocr=False`) | `table_auto` (`pdfplumber` cho bảng kẻ + `TATR ONNX` cho bảng không kẻ) |

---

## 3. Kết quả so sánh

### 3.1. OmniDocBench EN (755 trang tiếng Anh)

| Khía cạnh | Metric | `default_docling` | `plugged_docling` | `custom_parser` |
| :--- | :--- | :---: | :---: | :---: |
| **Layout** | `F1@0.50` (↑) | 58.12% | 60.72% | **72.56%** |
| | `mAP@0.50:0.95` (↑) | 26.68% | **36.57%** | 33.99% |
| **Text / OCR** | `NED` (↓) | 0.4324 | 0.2448 | **0.2358** |
| | `Similarity %` (↑) | 56.76% | 75.52% | **76.42%** |
| | `Micro CER %` (↓) | 41.56% | 24.79% | **20.04%** |
| **Reading Order** | `Block Match %` (↑) | 78.68% | 85.35% | **92.29%** |
| | `Kendall's Tau` (↑) | 0.9387 | 0.9433 | **0.9702** |
| | `NID` (↓) | 0.0491 | 0.0438 | **0.0265** |
| **Table Structure** | `Table Match %` (↑) | 80.66% | **84.77%** | 80.66% |
| | `TEDS Matched %` (↑) | 58.40% | 74.44% | **78.45%** |
| | `TEDS All %` (↑) | 47.10% | 63.11% | **63.27%** |
| | `TEDS-Struct All %` (↑) | 54.02% | **70.28%** | 69.97% |
| **Hiệu năng** | `Passed / Failed` | 755 / 0 | 755 / 0 | 755 / 0 |
| | `Avg s/trang` (1 GPU) (↓) | 6.55s | 4.68s | **3.62s** |
| | `Wall s/trang` (2 GPU) (↓) | 3.32s | 2.36s | **1.81s** |
| | `Peak RAM` (MB/worker) (↓) | 4,030 | 4,607 | **2,764** |
| | `Peak VRAM` (MB/GPU) (↓) | **4,615** | 12,247 | 12,987 |

### 3.2. OmniDocBench JASyn (518 trang tiếng Nhật)

| Khía cạnh | Metric | `default_docling` | `plugged_docling` | `custom_parser` |
| :--- | :--- | :---: | :---: | :---: |
| **Layout** | `F1@0.50` (↑) | 32.03% | 51.72% | **60.28%** |
| | `mAP@0.50:0.95` (↑) | 12.29% | 35.45% | **36.97%** |
| **Text / OCR** | `NED` (↓) | 0.9003 | 0.3476 | **0.3221** |
| | `Similarity %` (↑) | 9.97% | 65.24% | **67.79%** |
| | `Similarity %` — Horizontal (`442` trang) (↑) | 11.48% | 73.05% | **75.83%** |
| | `Micro CER %` (↓) | 89.59% | 32.08% | **31.15%** |
| **Reading Order** | `Block Match %` (↑) | 17.47% | **81.46%** | 80.60% |
| | `Kendall's Tau` (↑) | 0.7865\* | 0.6446 | **0.6888** |
| | `NID` (↓) | 0.0839\* | 0.2020 | **0.1781** |
| **Table Structure** | `Table Match %` (↑) | 30.79% | 95.32% | **95.81%** |
| | `TEDS Matched %` (↑) | 35.65% | **80.95%** | 78.86% |
| | `TEDS All %` (↑) | 10.98% | **77.16%** | 75.56% |
| | `TEDS-Struct All %` (↑) | 12.66% | 85.93% | **86.34%** |
| **Hiệu năng** | `Passed / Failed` | 518 / 0 | 518 / 0 | 518 / 0 |
| | `Avg s/trang` (1 GPU) (↓) | **1.91s** | 3.07s | 4.76s\*\* |
| | `Wall s/trang` (2 GPU) (↓) | **0.99s** | 1.57s | 4.76s\*\* |
| | `Peak RAM` (MB/worker) (↓) | **2,315** | 4,032 | 3,461 |
| | `Peak VRAM` (MB/GPU) (↓) | **2,625** | 10,509 | 14,893 |

*\*Ghi chú JASyn Reading Order:* `default_docling` chỉ khớp được **17.47%** khối đáp án (316/518 trang có ≥2 khối khớp), nên `Tau`/`NID` cao là do bỏ sót phần lớn khối khó; khi xét độ phủ thực tế, `plugged_docling` đạt `Block Match = 81.46%` (516/518 trang) và `custom_parser` đạt `80.60%` (516/518 trang).
*\*\*Ghi chú phần cứng JASyn (`custom_parser`):* Chạy với `doclayout-yolo` + `composed-dynamic` + `rapidocr-onnx-medium` (`ocr_lang="ja"`) + `table="auto"` (`TATR ONNX`) trên **Colab `1× T4`** (1 worker), nên `Wall s/trang` bằng `Avg s/trang (1 GPU)` = `4.76s`.

---

## 4. Kết luận

1. **Nhận xét:**
   * **`plugged_docling` vs `default_docling`:** Thay thế 3 plugin (`DocLayout-YOLO`, `PP-OCRv6_medium`, `UniTable`) kèm *Dynamic Image Scaling* cải thiện mạnh trên cả hai ngôn ngữ — đặc biệt trên tiếng Nhật, kéo `OCR Sim` từ `9.97% → 65.24%` và `TEDS All` từ `10.98% → 77.16%`, đồng thời chạy nhanh hơn trên tiếng Anh (`6.55s → 4.68s/trang`).
   * **`plugged_docling` vs `custom_parser`:**
     * Trên **tiếng Anh (EN)**: `custom_parser` dẫn đầu về bố cục (`F1@50` `72.56%` vs `60.72%`), OCR (`Sim` `76.42%` vs `75.52%`, `Micro CER` `20.04%` vs `24.79%`), thứ tự đọc (`Tau` `0.9702` vs `0.9433`), bảng (`TEDS All` `63.27%` vs `63.11%`), đồng thời **nhanh hơn** (`3.62s` vs `4.68s/trang`, `1.81s` vs `2.36s` wall) và nhẹ worker RAM hơn (`2,764` vs `4,607 MB`), đổi lại `Peak VRAM` cao hơn nhẹ (`12,987` vs `12,247 MB`).
     * Trên **tiếng Nhật (JASyn)**: `custom_parser` (`DocLayout-YOLO` + `composed-dynamic` + `PP-OCRv6_medium` `ocr_lang="ja"` + `TATR ONNX`) **vượt `plugged_docling` ở Layout** (`F1@50` `60.28%` vs `51.72%`, `mAP` `36.97%` vs `35.45%`), **OCR** (`Sim` `67.79%` vs `65.24%`, ngang `75.83%` vs `73.05%`, `Micro CER` `31.15%` vs `32.08%`), **Reading Order** (`Tau` `0.6888` vs `0.6446` trên cùng `516/518` trang), **Table Match %** (`95.81%` vs `95.32%`) và **`TEDS-Struct All`** (`86.34%` vs `85.93%`), bám sát `TEDS All` (`75.56%` vs `77.16%`), đồng thời nhẹ worker RAM hơn (`3,461` vs `4,032 MB`); đổi lại chậm hơn (`4.76s` vs `3.07s/trang` vì còn crop `250 DPI` OCR lại từng bảng) và tốn VRAM hơn (`14,893` vs `10,509 MB`).
   * **Ảnh hưởng của chữ dọc trên `JASyn`:** Nhóm tài liệu chữ dọc (`book_vertical`, `newspaper_vertical` — 76 trang) là nguyên nhân chính kéo điểm trung bình OCR và Reading Order (`Tau` / `NID`) của cả 3 pipeline xuống thấp; khi xét riêng 442 trang viết ngang, `custom_parser` đạt `OCR Sim = 75.83%` và `plugged_docling` đạt `73.05%`.

2. **Quyết định:**
   * **`custom_parser`** dẫn đầu trên **tiếng Anh** (`3.62s/trang`, worker RAM `2,764 MB`) và trên **tiếng Nhật** cũng đã vượt `plugged_docling` ở Layout, OCR, Reading Order và `TEDS-Struct All` (`86.34%`), bám sát `TEDS All` (`75.56%` vs `77.16%`) — phù hợp khi ưu tiên chất lượng tổng thể và đủ VRAM (`~15 GB`).
   * **`plugged_docling`** vẫn giữ lợi thế về `TEDS All` nội dung bảng tiếng Nhật (`77.16%`), tốc độ chạy 1-GPU nhanh hơn trên tiếng Nhật (`3.07s` vs `4.76s/trang`) và mức VRAM thấp hơn đáng kể (`10,509 MB` vs `14,893 MB`).
