# DocuMind Demo

Hệ thống parsing tài liệu đa định dạng (**PDF, DOCX, PPTX, XLSX** và ảnh/markup) theo kiến trúc hybrid **`Docling` + `Office COM → PaddleOCR-VL`**, kèm trích xuất **Comments / Speaker Notes**, **Strikethrough**, **VLM Enrichment** (bảng, biểu đồ, sơ đồ, công thức) và giao diện đối chiếu 2 cột (Split-View) với 2 bản Markdown: **Preview** (cho người đọc) và **Index** (cho AI/RAG).

---

## 1. Kiến trúc & Luồng xử lý (`pre → core → post`)

| Thành phần | Cổng | Vai trò |
| :--- | :---: | :--- |
| **Frontend (React + Vite)** | `5173` | Upload, xem PDF + Bounding Box, cột Comments lề phải, khay Speaker Note, Markdown / JSON |
| **Backend (FastAPI — Docker)** | `8000` | Pipeline `pre → core → post` (Docling, Paddle client, Structure, Notes, Strikethrough, Enrich, Render) |
| **Windows Office COM Server** | `8001` | Chạy trên Windows host để convert `.docx`/`.pptx`/`.xlsx` → PDF bằng Microsoft Office + xuất tọa độ comment Word |
| **PaddleOCR-VL Server** | Tunnel | Chạy trên Kaggle/Colab GPU (cần khi xử lý `.pdf` hoặc file Office phức tạp) |

```text
Frontend Upload (POST /api/documents) → lưu vào data/inputs/<doc_id>.<ext>
  ├── [1. pre]  normalize (đổi định dạng cũ/ảnh/csv/txt) → inspect (quét red flags / tách sheet .xlsx / Office COM → PDF)
  ├── [2. core] parse (Docling CPU / PaddleOCR-VL GPU) → unify → <doc_id>.json
  └── [3. post] structure (heading, furniture, footnote, caption, overlap)
                → annotate/notes (DOCX, PPTX + Speaker Notes, XLSX, PDF)
                → annotate/strikethrough (XML + OpenCV/VLM Vision)
                → enrich (OpenRouter VLM đọc bảng, biểu đồ, sơ đồ, công thức)
                → render (xuất <doc_id>.index.md & <doc_id>.preview.md)
                                        ↓
                              data/outputs/<doc_id>/
```

---

## 2. Yêu cầu trước khi chạy

- **Docker Desktop** (đang bật).
- **Máy Windows** có cài **Microsoft Office** (Word, PowerPoint, Excel) và Python (`pip install pywin32`).
- **OpenRouter API Key** (cho bước Enrich & Vision Strikethrough).

---

## 3. Hướng dẫn khởi chạy (4 bước theo đúng thứ tự)

### Bước 1 — Bật Kaggle/Colab PaddleOCR-VL Server *(tùy chọn nếu chỉ test file sạch đi Docling)*
1. Upload `src/backend/parsing/parser/server/kaggle.ipynb` lên **Kaggle** (hoặc `colab.ipynb` trên Google Colab).
2. Chọn **Accelerator: `GPU T4 x2`** và bật **Internet: `On`**.
3. Bấm **Save Version** → chọn **`Save & Run All (Commit)`** → trong *Advanced Settings* chọn **`Run with GPU for all sessions`** → **Save** *(server chạy nền tối đa 12 tiếng, đóng tab vẫn chạy)*.
4. Đợi ~4 phút rồi mở **Active Events → Logs** → copy link `PADDLE_URL = https://<random>.trycloudflare.com` (test thử bằng `GET <url>/health`). Dùng xong nhớ bấm **Cancel Run** để giữ quota GPU tuần.

### Bước 2 — Cấu hình `.env`
Copy file mẫu thành `.env`:
```powershell
Copy-Item src/backend/.env.example src/backend/.env
```
Mở `src/backend/.env` và điền ít nhất:
- `PADDLE_URL` *(link tunnel ở Bước 1)*
- `OPENROUTER_API_KEY`

*(Các cờ bật/tắt nhanh: `ENABLE_NOTES=1`, `ENABLE_STRIKETHROUGH=1`.)*

### Bước 3 — Chạy Windows Office COM Server trước *(trên Windows host)*
Mở 1 terminal tại thư mục `demo/` và chạy:
```powershell
python src/backend/office_com_server.py
```
Kiểm tra sẵn sàng: `http://localhost:8001/health` trả về `{"status": "ok", "platform": "win32"}`.

> Giữ cửa sổ terminal này chạy suốt quá trình sử dụng để container Docker gọi sang `http://host.docker.internal:8001`.

### Bước 4 — Chạy Docker Compose
Mở terminal khác tại thư mục `demo/` và chạy:
```powershell
docker compose up -d --build
```

Sau khi container lên xanh:
- **Frontend UI:** http://localhost:5173
- **Backend API / Swagger:** http://localhost:8000/docs

### Mẹo vận hành nhanh
- **Khi đổi `PADDLE_URL` hoặc biến trong `src/backend/.env`:** bắt buộc recreate container `backend` để nạp `.env` mới (`docker restart` không nạp lại `.env`):
  ```powershell
  docker compose up -d --force-recreate backend
  ```
- **Xem log backend:** `docker logs -f demo-backend-1`
- **Dừng toàn bộ Docker:** `docker compose down`
- **Chạy Backend local không qua Docker** *(từ `demo/src/`)*:
  ```powershell
  pip install -r backend/requirements.txt
  uvicorn backend.main:app --reload --port 8000
  ```
- **Kiểm tra lại tên tiếng Nhật trên PDF scan** dùng dữ liệu Tesseract cục bộ. Docker đã khai báo gói `tesseract-ocr-jpn`. Khi chạy local, đặt [jpn.traineddata](https://github.com/tesseract-ocr/tessdata_fast/blob/main/jpn.traineddata) trong thư mục `share/tessdata` của môi trường Python hoặc đặt `TESSDATA_PREFIX` trỏ đến thư mục chứa tệp. Nếu thiếu dữ liệu, backend giữ nguyên tên trong bảng và đoạn văn. Hai bước kiểm tra này không gửi ảnh ra ngoài.

---

## 4. Danh sách API

| Method | Endpoint | Công dụng |
| :--- | :--- | :--- |
| `GET` | `/health` | Kiểm tra server (`{"status": "ok"}`) |
| `POST` | `/api/documents` | Upload file (`FormData`: `file`, `do_enrich=true`). Trả `202` ngay và chạy nền. |
| `GET` | `/api/documents` | Lấy danh sách tài liệu (mới nhất lên đầu), tự nhận cả folder có sẵn trong `data/outputs/`. |
| `GET` | `/api/documents/{doc_id}` | Lấy trạng thái (`processing \| done \| error`), `stage`, `logs`, `metrics` *(thời gian, token, chi phí)*, `pdf_url`, `source_url`. |
| `GET` | `/api/documents/{doc_id}/json` | Lấy dữ liệu chính cho màn hình 2 cột (có `pages`, tọa độ `bbox` và `block.markdown.{preview, index}`). |
| `GET` | `/api/documents/{doc_id}/preview` | Lấy toàn bộ file `<doc_id>.preview.md` *(link ảnh đã được nối sẵn URL đầy đủ)*. |
| `GET` | `/api/documents/{doc_id}/index` | Lấy toàn bộ file `<doc_id>.index.md` *(bản Markdown sạch cho RAG)*. |
| `DELETE` | `/api/documents/{doc_id}` | Xóa tài liệu khỏi danh sách cùng file trong `data/inputs/` và `data/outputs/`. |
| `GET` | `/inputs/{filename}` | File gốc đã upload. |
| `GET` | `/files/{doc_id}/{path}` | File sinh ra trong quá trình xử lý (ảnh cắt ra từ tài liệu, ảnh trong comment, PDF đã convert...). |

- **Định dạng upload hỗ trợ**: `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.doc`, `.ppt`, `.xls`, `.odt`, `.odp`, `.ods`, `.rtf`, `.csv`, `.tsv`, `.txt`, `.md`, `.html`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`.
- **Mẹo test nhanh**: truyền `do_enrich=false` khi upload để bỏ qua bước gọi VLM (xong trong vài giây, không tốn API quota).
- **Mã lỗi cần bắt trên UI**: `404` (sai `doc_id`), `409` (gọi `/json` hay `/preview` lúc file vẫn đang `processing`), `500` (xử lý lỗi — hiển thị trường `error`).

### Ví dụ dữ liệu trả về từ `GET /api/documents/{doc_id}`
```json
{
  "doc_id": "report",
  "filename": "report.docx",
  "status": "done",
  "stage": "done",
  "red_flags": ["smartart", "chart"],
  "logs": [
    { "ts": "2026-12-02T09:50:03+00:00", "stage": "pre",  "action": "inspect", "message": "Red flags (smartart, chart) → routed to PDF" },
    { "ts": "2026-12-02T09:50:18+00:00", "stage": "core", "action": "unify",   "message": "Unified 42 blocks from PaddleOCR-VL" },
    { "ts": "2026-12-02T09:50:20+00:00", "stage": "post", "action": "enrich",  "message": "Enriched 2/4: figure 2/4 → chart" }
  ],
  "metrics": {
    "total_latency_ms": 49600,
    "stages": { "pre": { "latency_ms": 120 }, "core": { "latency_ms": 11280 }, "post": { "latency_ms": 38200 } },
    "steps": {
      "normalize": { "latency_ms": 15 },
      "inspect":   { "latency_ms": 105 },
      "parse":     { "latency_ms": 11100 },
      "unify":     { "latency_ms": 180 },
      "enrich":    { "latency_ms": 38100, "calls": 7, "input_tokens": 12450, "output_tokens": 3180, "thinking_tokens": 1420, "cost_usd": 0.0158 },
      "render":    { "latency_ms": 100 }
    },
    "tokens": { "input": 12450, "output": 3180, "thinking": 1420, "total": 17050 },
    "cost_usd": 0.0158,
    "model": "anthropic/claude-haiku-5.5"
  },
  "error": null,
  "source_url": "/inputs/report.docx",
  "pdf_url": "/files/report/report.pdf",
  "output_files": ["report.json", "report.index.md", "report.preview.md"]
}
```

---

## 5. Cách Frontend hiển thị nội dung & Ghép Split-View

| Nội dung trong Markdown | Cách Frontend hiển thị |
| :--- | :--- |
| Bảng thường & bảng có ô gộp (`rowspan`/`colspan`) | Bật plugin bảng (`remark-gfm`) và cho phép thẻ HTML (`rehype-raw`). |
| Ảnh `![...](http://.../files/{doc_id}/...)` | Hiển thị bình thường — backend đã tự nối sẵn đường dẫn ảnh đầy đủ. |
| Khối ```` ```mermaid ```` *(biểu đồ & sơ đồ đơn giản)* | Render bằng thư viện **`mermaid`**. |
| Khối ```` ```mxgraph ```` *(sơ đồ phức tạp dạng XML)* | Nhúng `https://viewer.diagrams.net/js/viewer-static.min.js` và gọi `window.GraphViewer?.processElements()`. |

### Quy trình ghép Frontend (3 bước)
1. **Upload file**: gửi `POST /api/documents` (`FormData`: `file`, `do_enrich`) → nhận về `doc_id`.
2. **Theo dõi tiến trình**: gọi lặp `GET /api/documents/{doc_id}` mỗi **1.5–2 giây** cho tới khi `status` là `"done"` hoặc `"error"`, cập nhật thanh tiến trình `pre → core → post` và `logs`.
3. **Hiển thị 2 cột (Split-View + Bounding Box + Comments)**:
   - Gọi `GET /api/documents/{doc_id}/json`.
   - **Cột trái (PDF Viewer):** hiển thị PDF từ `http://localhost:8000${doc.pdf_url}`, vẽ khung `bbox` theo tỷ lệ `%` so với `pages[page_no - 1]`, kèm chấm ghim `#1, #2...` + cột **Comments** lề phải + khay **Speaker Note** dưới chân slide có note.
   - **Cột phải (Inspector):** hiển thị từng block với `block.markdown[mode]` (`preview` | `index`), đồng bộ chọn/cuộn 2 chiều theo `id` và `target_block_id`.
