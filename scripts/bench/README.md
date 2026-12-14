# Chạy ba benchmark bằng P2

## Chạy độc lập trên máy thuê

Với một GPU, dùng `instance` để máy thuê tải trực tiếp các bản dataset đã ghim, kiểm tra PDF và chạy lại batch chưa xong khi tiến trình inference gặp lỗi. Cần thêm Git LFS và flock. Dùng thư mục mới cho lần deploy mới. Không deploy lại để tải kết quả.

```powershell
.venv/Scripts/python.exe -m scripts.bench.instance root@HOST PORT /workspace/bench-ID deploy
.venv/Scripts/python.exe -m scripts.bench.instance root@HOST PORT /workspace/bench-ID status
.venv/Scripts/python.exe -m scripts.bench.instance root@HOST PORT /workspace/bench-ID pull
.venv/Scripts/python.exe -m scripts.bench.instance root@HOST PORT /workspace/bench-ID finish
```

Khi máy local tắt, inference vẫn chạy bằng nohup. Giữ instance hoạt động. Thư mục result nằm trên ổ của instance và có thể mất khi hủy máy. Kiểm tra file complete, auto.exit và các batch trên máy thuê. Dùng pull để chỉ tải về, hoặc finish để tự tải, kiểm tra và chấm trên máy local. Dùng cùng giá trị --local cho một lần chạy và chọn thư mục khác nếu chuyển lần chạy. Mặc định là outputs/leaderboard_bench/run5070.

Khi triển khai mới trên RTX 5070 12 GB, dùng `deploy --profile high --memory 0.65` để tái lập cấu hình đã chọn trên mẫu 96 trang. Nếu chạy start.sh trực tiếp, đặt `BENCH_PROFILE=high VLLM_MEMORY=0.65`. Tỷ lệ bộ nhớ áp dụng cho vLLM, còn Paddle dùng bộ nhớ riêng. Chọn thư mục kết quả mới khi đổi cấu hình.

| Profile | Worker tài liệu | Worker render | Layout batch | Crop đồng thời | Crop chờ tối đa | Chờ gom batch |
|---|---:|---:|---:|---:|---:|---:|
| base | 8 | 2 | 4 | 32 | 128 | 20 ms |
| medium | 14 | 3 | 6 | 48 | 192 | 12 ms |
| high | 20 | 4 | 8 | 64 | 256 | 10 ms |

Lệnh finish chạy replay IR và raw trước khi chấm. Riêng ParseBench, lệnh gửi ảnh crop và ngữ cảnh của nhóm Charts tới anthropic/claude-haiku-5.5 qua OpenRouter, có tính phí. Cấu hình dùng OPENROUTER_API_KEY từ .env trên máy local, không xuất bản crop lên Hugging Face. Kết quả sau bổ sung được lưu dưới haiku, tách khỏi prediction gốc. Phần này dùng script documind_lunapro_charts_batch.py trong outputs/leaderboard_bench/scripts và module enrich của DocuMind-demo trên máy hiện tại.

Chạy các lệnh Python từ gốc repo bằng Python 3.12 của .venv. Gói GPU local nằm ở outputs/leaderboard_bench/gpu_ready/inputs.tar. Gói chứa mã inference và PDF đánh số, không chứa đáp án, khóa API hay scorer. Chỉ tải lên máy đã được cấp để chạy benchmark.

| Bộ | Tài liệu | Trang | Đầu ra |
|---|---:|---:|---|
| OmniDocBench v1.6_full | 1651 | 1651 | Markdown, bảng HTML |
| olmOCR-Bench | 1403 | 1403 | Markdown theo trang, repeat1 |
| ParseBench v2 | 4317 | 4319 | JSON theo 13 nhóm |

## Dữ liệu

Giữ datasets/OmniDocBench và hai checkout dưới outputs/leaderboard_bench/data. Bản olmOCR-bench dùng 54a96a6fb6a2bd3b297e59869491db4d3625b711, ParseBench-2 dùng 66b3830444683607d68ac247b4b0295e101dcc4c. Khi cần dựng lại, tải Git LFS cho bench_data của olmOCR và các PDF, JPG, test.json trong 13 nhóm ParseBench. Bật core.longpaths cho Git trên Windows.

Chỉ chạy lại hai lệnh sau khi cần thay gói. Giữ jobs.json cùng lần đóng gói đến khi tải xong. PIL có thể đổi timestamp của PDF khi dựng lại.

```powershell
.venv/Scripts/python.exe -m scripts.bench.prepare
.venv/Scripts/python.exe -m scripts.bench.bundle
```

## Triển khai

Máy Linux cần driver NVIDIA tương thích, uv, curl, tar, ssh và quyền tải model. Dùng máy mới hoặc thư mục riêng, một tiến trình ghi cho mỗi lần chạy. Kiểm tra fingerprint SSH trước khi dùng BatchMode.

```powershell
.venv/Scripts/python.exe -m scripts.bench.bundle --upload root@HOST PORT
```

Dùng thư mục mà lệnh trên in ra. Script tải tiếp từ kích thước hiện có, xác minh SHA-256 trước giải nén. Trên GPU, chuyển vào thư mục đó và chạy trong tmux hoặc dùng nohup. Thay 2 bằng 1 cho một GPU.

```bash
nohup bash scripts/bench/start.sh 2 result >run.log 2>&1 </dev/null &
```

Giữ nguyên thư mục result để chạy tiếp các batch chưa hoàn thành. Dùng thư mục khác khi đổi cấu hình hoặc mã. Xem run.log và server*.log. Mỗi GPU chạy một vLLM và một worker P2. Cấu hình dùng 8 luồng tài liệu, 2 worker render, 16 trang đang xử lý, crop batch 32, thời gian chờ 20 ms.

## Nhận kết quả trên Windows

Khởi động ngay khi inference bắt đầu. Thay REMOTE bằng đường dẫn tuyệt đối trên GPU. Bỏ --backup và hai đối số cuối nếu không có proxy.

```powershell
.venv/Scripts/python.exe -m scripts.bench.pull root@HOST PORT REMOTE/result outputs/leaderboard_bench/run01 --backup root@PROXY PROXY_PORT
```

Mỗi batch 32 tài liệu có tệp SHA-256 công bố sau khi đóng gói xong. Khi ngắt kết nối, máy nhận tiếp tục từ byte cuối và thử đường dự phòng. Sau 30 lỗi liên tiếp, chạy lại cùng lệnh. Không xoá bản remote khi chưa có verified.json của lần chạy mới. File này ghi nhận đủ mã tài liệu và checksum, không bảo đảm chất lượng OCR. Kiểm tra cảnh báo trong IR và các dự đoán rỗng trước khi trả GPU.

Mỗi thư mục saved/<id> có ir.json, layout.jsonl, blocks.jsonl trước ghép đoạn, raw.jsonl chứa chuỗi phản hồi HTTP của VLM theo trang và crop, prediction.json cùng meta.json. Tài liệu dùng text layer có thể không gọi VLM. File gpu-*.csv lấy mẫu mỗi giây, gpu-*.json ghi thời gian và thống kê. Chỉ so throughput với các lần bật cùng mức ghi dữ liệu.

## Chấm trên máy local

```powershell
.venv/Scripts/python.exe -m scripts.bench.score outputs/leaderboard_bench/run01 omni
.venv/Scripts/python.exe -m scripts.bench.score outputs/leaderboard_bench/run01 olm
.venv/Scripts/python.exe -m scripts.bench.score outputs/leaderboard_bench/run01 parse
```

Các lệnh dùng container documind-cjk đang chạy, .venv-olm và .venv-parsebench dưới outputs/leaderboard_bench. Log nằm trong scores/<bộ>/score.log. Bản Windows chuẩn hóa dấu phân cách đường dẫn PDF trong bản sao JSONL cho olmOCR. ParseBench dùng PaddleOCR-VL-1.8 cho cả Charts. Điểm cũ 79,12 dùng thêm Haiku cho Charts, cần ghi rõ khác biệt khi báo cáo.

## Replay local

Chỉ cần chạy lại score trên thư mục gốc khi thay đổi scorer. Nếu thử thay đổi pipeline, chọn một trong ba chế độ dưới đây. Mỗi lần chạy dùng một thư mục đầu ra mới. Lệnh mặc định xử lý cả ba bộ, thêm `--kind omni`, `--kind olm` hoặc `--kind parse` để giới hạn một bộ.

| Chế độ | Đầu vào | Phần chạy lại |
|---|---|---|
| ir | IR đã tải về | Xuất Markdown hoặc JSON từ IR |
| blocks | PDF đã đóng gói, layout và block nhận dạng | Dựng lại IR, gộp đoạn và xuất prediction |
| raw | PDF đã đóng gói, layout, phản hồi VLM và block đối chiếu | Cắt vùng theo layout đã lưu, phát lại phản hồi, xử lý retry, dựng IR và xuất prediction |

```powershell
$src = "outputs/leaderboard_bench/run01"
.venv/Scripts/python.exe -m scripts.bench.replay $src outputs/leaderboard_bench/check-ir --mode ir
.venv/Scripts/python.exe -m scripts.bench.replay $src outputs/leaderboard_bench/check-blocks --mode blocks
.venv/Scripts/python.exe -m scripts.bench.replay $src outputs/leaderboard_bench/check-raw --mode raw
.venv/Scripts/python.exe -m scripts.bench.score outputs/leaderboard_bench/check-raw omni
```

Giữ nguyên thư mục gpu_ready/input, hoặc dùng `--inputs` trỏ tới thư mục input giải nén từ đúng inputs.tar. Chế độ ir không cần PDF. Cả ba chế độ dùng jobs.json, verified.json, saved/config.json, meta.json và prediction.json của lần chạy đã tải. Bản ghi cũ thiếu trường kiểm tra không đủ để chạy các lệnh này.

Replay mặc định đối chiếu nội dung từng prediction, kể cả timestamp ParseBench. Chế độ raw còn so sánh block trước gộp. File replay.json ghi những tài liệu khác biệt. Nếu cố ý thử renderer hoặc hậu xử lý mới, dùng `--allow-changes` để cho phép chấm các thay đổi này. Cờ này vẫn giữ kiểm tra checksum, tên file, trang, crop, tham số yêu cầu và số phản hồi. Thư mục chưa qua kiểm tra sẽ thiếu verified.json.

Replay dùng lại phản hồi cho từng trang và tác vụ crop, theo thứ tự retry của tác vụ. Không gọi model hoặc API. Thay đổi ảnh đầu vào, vùng nhận dạng, prompt hay thứ tự gọi model có thể cần inference mới. Kết quả replay không dùng để đo tốc độ GPU.

## Kiểm thử

```powershell
.venv/Scripts/python.exe -m pytest scripts/bench tests -q
```

Test chạy tiến trình P2 thật với detector và phản hồi HTTP giả lập. Để xác minh môi trường thuê, kiểm tra những batch đầu có layout và phản hồi hợp lệ trước khi kết luận về chất lượng hay tốc độ GPU.
