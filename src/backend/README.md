# DocuMind Backend (Parsing Service)

Backend FastAPI xử lý tài liệu đa định dạng theo 3 giai đoạn **`pre → core → post`**, trả về dữ liệu có tọa độ Bounding Box để Frontend làm giao diện đối chiếu 2 cột (Split-View), kèm 2 bản Markdown: **Preview** (cho người đọc) và **Index** (cho AI/RAG).

---

## 1. Luồng xử lý (`pre → core → post`)

```text
Frontend Upload (POST /api/documents) → lưu vào data/inputs/<doc_id>.<ext>
  ├── [1. pre]  normalize (đổi định dạng cũ/ảnh/csv/txt) → inspect (quét red flags / tách sheet .xlsx)
  ├── [2. core] parse (Docling CPU / PaddleOCR-VL trên Kaggle GPU) → gộp dữ liệu → <doc_id>.json
  └── [3. post] enrich (OpenRouter VLM đọc bảng, biểu đồ, sơ đồ) → render (xuất index.md & preview.md)
                                        ↓
                              data/outputs/<doc_id>/
```

---

## 2. Cách Frontend hiển thị nội dung *(quan trọng)*

### Nên gọi API nào cho giao diện?
- **Màn hình đối chiếu 2 cột (PDF + Bounding Box)**: gọi `GET /api/documents/{doc_id}/json`.
  - Trong JSON trả về, `pages` chứa kích thước (`width`, `height`) từng trang PDF.
  - Mỗi phần tử trong `blocks` đã có sẵn:
    - **Tọa độ**: `provenance.page_no` và `provenance.bbox` (`[x1, y1, x2, y2]`) để vẽ khung Bounding Box lên PDF.
    - **Nội dung Markdown sẵn 2 chế độ**: `block.markdown.preview` (hiển thị đẹp) và `block.markdown.index` (bản sạch cho RAG). FE chỉ cần đặt nút gạt `mode = "preview" | "index"` rồi lấy `block.markdown[mode]` đưa vào component Markdown.
- **Nút xem / tải toàn bộ file Markdown**: gọi `GET /api/documents/{doc_id}/preview` hoặc `/index`.

### Component hiển thị Markdown trên Frontend cần hỗ trợ 4 loại nội dung
| Nội dung trong Markdown | Cách Frontend hiển thị |
| :--- | :--- |
| Bảng thường & bảng có ô gộp (`rowspan`/`colspan`) | Bật plugin bảng (`remark-gfm`) và cho phép thẻ HTML (`rehype-raw`). |
| Ảnh `![...](http://.../files/{doc_id}/...)` | Hiển thị bình thường — backend đã tự nối sẵn đường dẫn ảnh đầy đủ. |
| Khối ```` ```mermaid ```` *(biểu đồ & sơ đồ đơn giản)* | Khi gặp code block tên `mermaid`, dùng thư viện **`mermaid`** vẽ thành hình. |
| Khối ```` ```mxgraph ```` *(sơ đồ phức tạp dạng XML)* | Khi gặp code block tên `mxgraph`, dùng **draw.io Viewer** vẽ thành hình (xem bên dưới). |

### Cách vẽ khối ```` ```mxgraph ```` thành hình bằng draw.io Viewer
1. Thêm 1 dòng script miễn phí của draw.io vào `index.html`:
   ```html
   <script src="https://viewer.diagrams.net/js/viewer-static.min.js"></script>
   ```
2. Khi gặp code block `mxgraph`, render ra thẻ `<div>` này rồi gọi `window.GraphViewer?.processElements()` (trong `useEffect` nếu dùng React):
   ```html
   <div class="mxgraph" data-mxgraph='{"highlight":"#0000ff","nav":true,"resize":true,"xml":"<CHUỖI_XML>"}'></div>
   ```

---

## 3. Hướng dẫn chạy & Cấu hình

### 3.1. Bật Kaggle PaddleOCR-VL Server *(cần khi parse `.pdf` hoặc file Office có hình/biểu đồ)*
1. Upload `src/backend/parsing/parser/server/kaggle.ipynb` lên **Kaggle** (hoặc dùng `src/backend/parsing/parser/server/colab.ipynb` trên Google Colab).
2. Ở thanh bên phải, chọn **Accelerator: `GPU T4 x2`** và bật **Internet: `On`**.
3. Bấm **Save Version** (góc trên phải) → chọn **`Save & Run All (Commit)`** → trong *Advanced Settings* chọn **`Run with GPU for all sessions`** → bấm **Save** *(server tự chạy nền tối đa 12 tiếng, đóng tab trình duyệt vẫn chạy)*.
4. Đợi ~4 phút rồi mở **Active Events** (góc dưới trái) → xem **Logs** → copy link `PADDLE_URL = https://<random>.trycloudflare.com` (test thử bằng `GET <url>/health`). Dùng xong nhớ bấm **Cancel Run** để giữ quota GPU tuần.

> Nếu chỉ test file sạch đi nhánh Docling (`.md`, `.html`, `.docx`/`.xlsx` không có biểu đồ/hình phức tạp) thì **chưa cần** bật Kaggle.

### 3.2. Cấu hình `.env`
Copy `src/backend/.env.example` thành `src/backend/.env`:
```env
PADDLE_URL=https://your-tunnel-url.trycloudflare.com
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_MODEL=anthropic/claude-haiku-5.5
```

### 3.3. Chạy server
- **Docker Compose** *(khuyến nghị, chạy từ thư mục `demo/`)*:
  ```bash
  docker compose up --build
  ```
- **Local** *(chạy từ `demo/src/`, máy cần có sẵn LibreOffice `soffice` nếu convert Office)*:
  ```bash
  pip install -r backend/requirements.txt
  uvicorn backend.main:app --reload --port 8000
  ```

Server chạy tại `http://localhost:8000` (Swagger UI để test nhanh: `http://localhost:8000/docs`, CORS đã mở `*`).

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
| `GET` | `/files/{doc_id}/{path}` | File sinh ra trong quá trình xử lý (ảnh cắt ra từ tài liệu, PDF đã convert...). |

- **Định dạng upload hỗ trợ**: `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.doc`, `.ppt`, `.xls`, `.odt`, `.odp`, `.ods`, `.rtf`, `.csv`, `.tsv`, `.txt`, `.md`, `.html`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`.
- **Mẹo test nhanh cho FE**: truyền `do_enrich=false` khi upload để bỏ qua bước gọi VLM (xong trong vài giây, không tốn API quota).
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

## 5. Quy trình ghép Frontend (3 bước)

1. **Upload file**: gửi `POST /api/documents` (`FormData`: `file`, `do_enrich`) → nhận về `doc_id`.
2. **Hiển thị tiến trình**: gọi lặp `GET /api/documents/{doc_id}` mỗi **1.5–2 giây** cho tới khi `status` là `"done"` hoặc `"error"`:
   - Vẽ thanh tiến trình 3 bước theo `stage`: **`pre` → `core` → `post`**.
   - Hiện danh sách `logs` theo dạng `[stage / action] message`.
   - Khi xong, hiển thị thời gian, tổng token và chi phí từ `metrics`.
3. **Hiển thị giao diện đối chiếu 2 cột (Split-View + Bounding Box)**:
   - Gọi `GET /api/documents/{doc_id}/json`.
   - **Cột trái**: lặp mảng `blocks`, hiển thị `block.markdown[mode]` (`preview` hoặc `index`) trong thẻ `<div onMouseEnter / onClick>`.
   - **Cột phải**: mở file PDF từ `http://localhost:8000${doc.pdf_url}` *(có sẵn cho cả `.pdf` lẫn `.docx`/`.pptx` đã convert PDF)*.
   - **Vẽ khung Bounding Box**: lấy `page_no` và `bbox = [x1, y1, x2, y2]` của block đang chọn, đổi sang tỷ lệ `%` dựa theo kích thước trang trong `pages[page_no - 1]`:
     - `left = x1 / width * 100%`, `top = y1 / height * 100%`
     - `boxWidth = (x2 - x1) / width * 100%`, `boxHeight = (y2 - y1) / height * 100%`
     *(Dùng `%` nên khung luôn khớp chính xác dù người dùng phóng to hay thu nhỏ PDF).*
