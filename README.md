# NOTE – Mô tả dự án Trợ lý tra cứu Sổ tay sinh viên (RAG)

Tài liệu ghi chú nội bộ: mô tả **toàn bộ quá trình xử lý** của hệ thống và **chức năng của từng file** trong thư mục dự án.

---

## 1. Tổng quan

Ứng dụng hỏi đáp trên file PDF *Sổ tay sinh viên* theo kỹ thuật **RAG (Retrieval-Augmented Generation)**:

1. Đọc PDF, cắt thành các đoạn nhỏ (chunk) theo cấu trúc **"Điều N"**, chuyển mỗi đoạn thành vector (embedding) và lưu vào cơ sở dữ liệu vector **ChromaDB**.
2. Khi người dùng hỏi, hệ thống tìm các đoạn giống câu hỏi nhất, ghép chúng vào prompt và gửi cho mô hình ngôn ngữ (LLM). LLM chỉ được trả lời dựa trên các đoạn đó và phải **ghi nguồn (Điều …, trang X)**.
3. Nếu không có đoạn nào đủ liên quan, hệ thống **không gọi LLM** mà trả về câu cố định `"Sổ tay không đề cập nội dung này."` để tránh bịa đặt.

Ngoài chế độ có RAG, hệ thống còn có chế độ **không RAG** (hỏi thẳng LLM) và **so sánh cả hai** để làm minh hoạ cho seminar.

### Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Đọc PDF | PyMuPDF (`pymupdf` / `fitz`) |
| Embedding | `sentence-transformers` – mặc định `paraphrase-multilingual-MiniLM-L12-v2` (đa ngôn ngữ, giới hạn 128 token) |
| CSDL vector | ChromaDB (lưu bền vững tại `./chroma_db`, độ đo cosine) |
| LLM | Gemini (mặc định) / OpenAI / Ollama (chạy cục bộ) |
| Backend | FastAPI + Uvicorn (cổng 8000) |
| Giao diện | Streamlit (cổng 8501) |

---

## 2. Kiến trúc

```
 Người dùng (trình duyệt)
        │
        ▼
 ┌──────────────┐   HTTP (requests)   ┌──────────────┐   gọi hàm Python   ┌──────────────┐
 │   app.py     │ ──────────────────► │   api.py     │ ─────────────────► │ rag_core.py  │
 │  Streamlit   │ ◄────────────────── │   FastAPI    │ ◄───────────────── │  lõi RAG     │
 │  cổng 8501   │        JSON         │  cổng 8000   │                    └──────┬───────┘
 └──────────────┘                     └──────────────┘                           │
                                                                                 ├──► SentenceTransformer (embedding)
 ┌──────────────┐   gọi hàm Python trực tiếp (không qua API)                     ├──► ChromaDB  ./chroma_db
 │ evaluate.py  │ ─────────────────────────────────────────────────────────────► ├──► PDF      ./data/so_tay.pdf
 │     CLI      │                                                                └──► LLM: Gemini / OpenAI / Ollama
 └──────────────┘
```

- **`rag_core.py`** chứa toàn bộ logic RAG; các file khác chỉ là lớp vỏ gọi vào nó.
- **`app.py`** không import `rag_core`; nó chỉ gọi backend qua HTTP. Vì vậy **khoá API LLM chỉ cần đặt ở tiến trình backend**.
- **`evaluate.py`** import thẳng `rag_core`, chạy độc lập, không cần backend.

---

## 3. Quá trình xử lý chi tiết

### Pha 1 – Lập chỉ mục (indexing)

Kích hoạt khi bấm **"Lập chỉ mục"** trên giao diện (→ `POST /index`) hoặc chạy `evaluate.py --pdf ...`. Hàm chính: `rag_core.build_index()`.

| Bước | Hàm | Việc làm |
|---|---|---|
| 1. Đọc PDF | `extract_pages` | Lấy văn bản từng trang bằng PyMuPDF → `[{"page": 1, "text": ...}, ...]` (trang đánh số từ 1). |
| 2. Kiểm tra PDF scan | `is_scanned` | Nếu trung bình < 30 ký tự/trang → coi là ảnh scan, báo lỗi "cần OCR trước". |
| 3. Bỏ header/footer | `remove_repeated_lines` | Dòng ngắn (< 120 ký tự) xuất hiện trên > 50% số trang thì bị xoá. Chữ số được thay bằng `#` khi so sánh (`_normalize_line`) để "Trang 3" và "Trang 4" được coi là cùng một dòng. Bỏ qua nếu PDF < 4 trang. |
| 4. Tách mục theo "Điều" | `build_sections` | Duyệt từng dòng: dòng khớp `CHAPTER_RE` (Chương/PHẦN …) → cập nhật chương hiện tại; dòng khớp `HEADING_RE` ("Điều 12.", "ĐIỀU 12 -" …) → mở một `Section` mới. Phần trước Điều đầu tiên gom vào mục "Phần mở đầu". **Mỗi từ lưu kèm số trang** của nó. |
| 5. Chia chunk | `split_section` / `make_chunks` | Cắt mỗi mục thành cửa sổ trượt `CHUNK_WORDS` từ (mặc định 80), chồng lấn `CHUNK_OVERLAP` từ (mặc định 20). Chunk thứ 2 trở đi của cùng một Điều được thêm tiền tố `"<tên Điều> (tiếp): "` để giữ ngữ cảnh. Mỗi chunk ghi `page` (trang đầu), `page_end` (trang cuối), `section`, `chapter`. |
| 6. Tạo lại collection | `build_index` | **Xoá** collection `so_tay_sv` cũ rồi tạo mới với `hnsw:space = cosine`. |
| 7. Embedding + lưu | `embed`, `col.add` | Mã hoá theo lô 256 chunk, vector được chuẩn hoá độ dài 1; lưu `id = chunk_<i>`, văn bản, vector và metadata vào ChromaDB. |
| 8. Thống kê | `count_too_long` | Đếm số chunk vượt giới hạn token của mô hình embedding (phần vượt sẽ bị cắt khi mã hoá). Trả về `{pages, sections, chunks, too_long, token_limit}`. |

### Pha 2 – Hỏi đáp (question answering)

Kích hoạt khi gõ câu hỏi trên giao diện (→ `POST /ask`). Hàm chính: `rag_core.answer_with_rag()`.

1. **Truy xuất** (`retrieve`): embedding câu hỏi → truy vấn ChromaDB lấy top-K đoạn gần nhất. Điểm tương đồng = `1 - khoảng cách cosine`.
2. **Lọc theo ngưỡng**: giữ lại các đoạn có `score >= MIN_SCORE` (mặc định 0.30).
3. **Không có đoạn nào đạt ngưỡng** → trả ngay `NOT_FOUND_MSG`, **không gọi LLM** (`llm_called = False`).
4. **Ghép ngữ cảnh** (`build_context`): mỗi đoạn có nhãn `[Đoạn i | Điều … | trang X-Y]` để LLM dùng ghi nguồn.
5. **Ghép prompt** (`RAG_PROMPT`) với 4 quy tắc bắt buộc: chỉ dùng thông tin trong đoạn trích; nếu không có thì trả đúng câu `NOT_FOUND_MSG`; giữ nguyên số liệu; ghi nguồn `(Điều ..., trang X)` sau mỗi ý.
6. **Gọi LLM** (`call_llm`) với `SYSTEM_PROMPT` ("Bạn là trợ lý tra cứu Sổ tay sinh viên…"), `temperature = 0.1`.
7. Trả về `(câu trả lời, toàn bộ hits, có gọi LLM hay không)`. Lưu ý: danh sách hits trả về gồm **cả các đoạn dưới ngưỡng**; giao diện đánh dấu chúng là "dưới ngưỡng, không dùng".

Chế độ **không RAG** (`answer_without_rag`) gửi nguyên câu hỏi cho LLM, không kèm đoạn trích nào.

---

## 4. Chức năng từng file

### 4.1. `rag_core.py` – Lõi RAG (368 dòng)

Toàn bộ logic xử lý. Chia thành 6 phần:

**Cấu hình** (đọc biến môi trường **một lần lúc import**):

| Hằng số | Biến môi trường | Mặc định |
|---|---|---|
| `EMBED_MODEL_NAME` | `EMBED_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `CHROMA_DIR` | `CHROMA_DIR` | `./chroma_db` |
| `COLLECTION_NAME` | `COLLECTION_NAME` | `so_tay_sv` |
| `CHUNK_WORDS` | `CHUNK_WORDS` | 80 |
| `CHUNK_OVERLAP` | `CHUNK_OVERLAP` | 20 |
| `TOP_K` | `TOP_K` | 5 |
| `MIN_SCORE` | `MIN_SCORE` | 0.30 |
| `DEFAULT_MODELS["gemini"]` | `GEMINI_MODEL` | `gemini-3.8-flash` |
| `DEFAULT_MODELS["openai"]` | `OPENAI_MODEL` | `gpt-4o-mini` |
| `DEFAULT_MODELS["ollama"]` | `OLLAMA_MODEL` | `qwen2.5:7b` |
| `OLLAMA_URL` | `OLLAMA_URL` | `http://localhost:11434` |
| `LLM_TIMEOUT` | `LLM_TIMEOUT` | 60 giây |

Cùng các hằng: `NOT_FOUND_MSG`, `HEADING_RE` (nhận dạng "Điều N"), `CHAPTER_RE` (nhận dạng "Chương/Phần + số La Mã hoặc số").

**Các hàm:**

| Nhóm | Hàm | Chức năng |
|---|---|---|
| 1. Đọc PDF | `extract_pages(pdf_path)` | Trích văn bản theo trang. |
| | `is_scanned(pages)` | Phát hiện PDF dạng ảnh scan. |
| | `_normalize_line(line)` | Chuẩn hoá dòng (chữ thường, số → `#`) để so sánh. |
| | `remove_repeated_lines(pages, ratio=0.5)` | Loại header/footer lặp lại. |
| 2. Chia chunk | `Section` (dataclass) | Một mục: `title`, `chapter`, `words = [(từ, trang), ...]`. |
| | `build_sections(pages)` | Gom văn bản thành các mục theo "Điều". |
| | `split_section(section, max_words, overlap)` | Cắt một mục thành các chunk chồng lấn. |
| | `make_chunks(pages, ...)` | Gộp hai bước trên cho toàn bộ tài liệu. |
| 3. Embedding + Chroma | `get_embed_model()` | Nạp mô hình embedding một lần (singleton). |
| | `get_chroma()` | Tạo `PersistentClient` một lần (singleton). |
| | `embed(texts)` | Mã hoá văn bản thành vector đã chuẩn hoá. |
| | `count_too_long(chunks)` | Đếm chunk vượt `max_seq_length` của mô hình. |
| | `build_index(pdf_path, ...)` | Toàn bộ Pha 1, trả về thống kê. |
| | `index_size()` | Số chunk đang có trong collection (0 nếu chưa có). |
| 4. Truy xuất | `retrieve(question, k)` | Tìm top-K đoạn, trả về `text, page, page_end, section, score`. |
| | `page_label(hit)` | Sinh nhãn "trang 5" hoặc "trang 5-6". |
| 5. LLM | `call_llm(prompt, provider, model, temperature)` | Gọi Gemini (`google-genai`), OpenAI (`openai`) hoặc Ollama (HTTP `/api/chat`). SDK được import bên trong từng nhánh nên chỉ cần cài thư viện của provider đang dùng. Ollama có timeout tối thiểu 300 giây. |
| 6. Hỏi đáp | `build_context(hits)` | Ghép các đoạn kèm nhãn nguồn. |
| | `answer_with_rag(question, k, min_score, provider, model)` | Toàn bộ Pha 2; in log thời gian truy xuất và thời gian LLM ra console. |
| | `answer_without_rag(question, provider, model)` | Hỏi thẳng LLM, không có ngữ cảnh. |

### 4.2. `api.py` – Backend FastAPI (181 dòng)

Lớp HTTP bọc quanh `rag_core`. Chạy: `uvicorn api:app --reload --port 8000`. Tài liệu Swagger tự sinh ở `http://localhost:8000/docs`.

- **Khởi động** (`lifespan`): nạp sẵn mô hình embedding để request đầu không bị chậm.
- **CORS**: cho phép mọi nguồn (`*`), đổi được qua biến `CORS_ORIGINS`.
- **Khoá lập chỉ mục** (`_index_lock`): chỉ cho một lần lập chỉ mục chạy tại một thời điểm; trong lúc đó `/ask` và `/index` mới đều trả lỗi 409.
- **`_last_stats`**: lưu thống kê lần lập chỉ mục gần nhất (chỉ trong bộ nhớ, mất khi khởi động lại server).

**Schema (Pydantic):** `Hit`, `AskRequest`, `AskResponse`, `IndexResponse`, `StatusResponse`.

**Các endpoint:**

| Phương thức | Đường dẫn | Chức năng | Lỗi có thể trả về |
|---|---|---|---|
| GET | `/health` | Trả `{"status": "ok"}`; `run.ps1` dùng để chờ backend sẵn sàng. | – |
| GET | `/config` | Tham số mặc định (chunk, K, ngưỡng, model mặc định, mô hình embedding) để giao diện hiển thị. | – |
| GET | `/index/status` | `ready` (đã có chỉ mục chưa), `chunks`, `indexing` (đang lập chỉ mục không), `last_stats`. | – |
| POST | `/index` | Nhận file PDF (form-data: `file`, `chunk_words` 20–400, `chunk_overlap` 0–200) và lập chỉ mục. | 400: không phải PDF / overlap ≥ chunk / PDF scan; 409: đang lập chỉ mục |
| POST | `/ask` | JSON: `question` (1–1000 ký tự), `mode` = `rag` / `no_rag` / `compare`, `top_k` 1–20, `min_score` 0–1, `provider`, `model`. | 409: chưa có chỉ mục / đang lập chỉ mục; 502: lỗi gọi LLM (sai khoá, sai tên model, Ollama chưa chạy, hết quota…) |

**Quy trình `/index`:** ghi file tải lên vào `data/so_tay.pdf.uploading` → lập chỉ mục từ file tạm → thành công thì đổi tên thành `data/so_tay.pdf` (**ghi đè** file cũ); thất bại do `ValueError` thì xoá file tạm.

### 4.3. `app.py` – Giao diện Streamlit (174 dòng)

Chạy: `streamlit run app.py` (cần backend chạy trước). Địa chỉ backend lấy từ biến `API_URL` (mặc định `http://localhost:8000`).

- **`api(method, path, ...)`**: hàm gọi HTTP dùng chung, trả `(dữ liệu, thông báo lỗi)`; dịch lỗi kết nối, timeout, lỗi kiểm tra dữ liệu của FastAPI thành câu tiếng Việt dễ đọc.
- **`get_config()`**: lấy `/config`, cache 60 giây. Nếu không kết nối được backend thì hiện lỗi và dừng trang.
- **Thanh bên (sidebar)** gồm 4 phần:
  1. *Tài liệu*: tải PDF, chỉnh "Từ / chunk" và "Chồng lấn", nút **Lập chỉ mục** (timeout 30 phút). Hiển thị trạng thái chỉ mục và cảnh báo nếu có đoạn vượt giới hạn token.
  2. *Mô hình ngôn ngữ*: chọn provider, sửa tên model.
  3. *Truy xuất*: thanh trượt K (1–15) và ngưỡng tương đồng.
  4. *Chế độ*: Có RAG / Không RAG / So sánh cả hai; nút xoá lịch sử.
- **Khu vực chính**: khung chat. Lịch sử lưu trong `st.session_state.messages`.
  - `render_answer`: chế độ so sánh hiển thị hai cột "Không RAG" và "Có RAG".
  - `show_sources`: mục mở rộng liệt kê các đoạn trích (Điều, trang, điểm tương đồng), đánh dấu đoạn dưới ngưỡng.
  - Dưới mỗi câu trả lời: provider · model · thời gian xử lý.

### 4.4. `evaluate.py` – Đánh giá (128 dòng)

Script dòng lệnh lấy số liệu cho **Chương 5** của báo cáo. Gọi `rag_core` trực tiếp.

**Tham số:**

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--pdf` | – | Nếu có: lập chỉ mục lại từ file này trước khi đánh giá |
| `--questions` | `questions.csv` | Bộ câu hỏi |
| `--out` | `results.csv` | File kết quả |
| `--k` | `TOP_K` | Số đoạn truy xuất |
| `--min-score` | `MIN_SCORE` | Ngưỡng |
| `--provider` / `--model` | gemini / mặc định | LLM |
| `--no-llm` | tắt | Chỉ đo bộ truy xuất, không tốn lượt gọi API |
| `--sleep` | 0 | Nghỉ giữa các câu (tránh lỗi 429) |

**Với mỗi câu hỏi:**
- Chạy RAG và không RAG (trừ khi `--no-llm`), đo thời gian từng chế độ.
- Ghi các trang được truy xuất và điểm của đoạn top-1.
- **Hit@K** (`page_hit`): đúng nếu có ít nhất một đoạn trong top-K phủ `expected_page` (trong khoảng `page`–`page_end`).
- **Câu ngoài phạm vi** (`type = ngoai_pham_vi`): RAG được tính là từ chối đúng nếu câu trả lời chứa đúng chuỗi `NOT_FOUND_MSG`; không RAG thì ước lượng theo từ khoá ("không có thông tin", "không biết", "không rõ", "không đề cập").

**Đầu ra:** in tổng hợp Hit@K, tỉ lệ từ chối đúng, thời gian trung bình; ghi `results.csv` (UTF-8 có BOM để Excel đọc đúng tiếng Việt). Hai cột `rag_correct` / `no_rag_correct` để **nhóm tự chấm tay** (1 = đúng, 0 = sai).

### 4.5. `questions.csv` – Bộ câu hỏi mẫu

Cột: `question`, `expected_answer`, `expected_page`, `type`. Hiện có 9 câu (chưa điền đáp án và trang):

| Loại (`type`) | Ý nghĩa | Số câu |
|---|---|---|
| `truc_tiep` | Hỏi trực tiếp, dùng từ ngữ giống sổ tay | 4 |
| `dien_dat_khac` | Diễn đạt khác đi (ví dụ "bị đuổi học" thay vì "buộc thôi học") | 3 |
| `ngoai_pham_vi` | Không có trong sổ tay; để trống `expected_page` | 2 |

README khuyến nghị nên có 20–30 câu.

### 4.6. `run.ps1` – Chạy nhanh trên Windows

1. Cảnh báo nếu chưa đặt `GEMINI_API_KEY`.
2. Dùng Python trong `.venv` nếu có, không thì dùng `python` hệ thống.
3. Khởi động backend `uvicorn api:app --port 8000` ở nền.
4. Gọi `/health` mỗi 2 giây (tối đa ~10 phút) để chờ backend nạp xong mô hình embedding.
5. Chạy Streamlit; khi tắt Streamlit (Ctrl+C) thì tự dừng backend.

### 4.7. Các file khác

| File / thư mục | Chức năng |
|---|---|
| `requirements.txt` | Thư viện: pymupdf, sentence-transformers, chromadb, streamlit, requests, google-genai, openai, fastapi, uvicorn[standard], python-multipart (cần cho upload form-data). |
| `.env.example` | Chỉ là **tài liệu** liệt kê biến môi trường; không có code nào tự đọc file này, phải tự đặt biến bằng `$env:...` hoặc `export`. |
| `README.md` | Hướng dẫn cài đặt, chạy, gọi API, lấy số liệu và xử lý lỗi thường gặp. |
| `CLAUDE.md` | Hướng dẫn cho Claude Code khi làm việc với dự án. |
| `data/so_tay.pdf` | File sổ tay đã tải lên gần nhất (luôn bị ghi đè khi tải file mới). |
| `chroma_db/` | Dữ liệu ChromaDB (`chroma.sqlite3` + thư mục chỉ mục HNSW). Có thể xoá để làm sạch; khi đó cần lập chỉ mục lại. |
| `results.csv` | Sinh ra bởi `evaluate.py` (chưa có cho đến khi chạy). |

---

## 5. Cách chạy

```powershell
# Cài đặt (một lần)
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Đặt khoá API (ở cửa sổ chạy backend)
$env:GEMINI_API_KEY="khoa_cua_ban"

# Cách 1: một lệnh
.\run.ps1

# Cách 2: hai cửa sổ
uvicorn api:app --reload --port 8000     # cửa sổ 1
streamlit run app.py                     # cửa sổ 2

# Đánh giá
python evaluate.py --pdf data/so_tay.pdf --questions questions.csv --sleep 2
python evaluate.py --questions questions.csv --no-llm
```

- Giao diện: http://localhost:8501
- Swagger API: http://localhost:8000/docs
- Lần chạy đầu tải mô hình embedding khoảng 470 MB.
- Dùng Ollama: cài Ollama, `ollama pull qwen2.5:7b`, chạy `ollama serve`.

---

## 6. Lưu ý và điểm cần nhớ

- **Thay đổi `NOT_FOUND_MSG` hoặc `RAG_PROMPT` ảnh hưởng tới đánh giá**, vì `evaluate.py` nhận diện câu từ chối bằng cách so khớp đúng chuỗi này.
- **Đổi mô hình embedding** (ví dụ `EMBED_MODEL=BAAI/bge-m3`, tốt hơn cho tiếng Việt nhưng nặng hơn) thì **bắt buộc lập chỉ mục lại**.
- **Giới hạn 128 token** của MiniLM: nếu giao diện cảnh báo có đoạn vượt giới hạn, giảm "Từ / chunk".
- Nếu sổ tay đánh mục kiểu khác "Điều N" (ví dụ "1.2."), phải sửa `HEADING_RE` trong `rag_core.py`; nếu không, cả tài liệu sẽ dồn vào một mục "Phần mở đầu" và nguồn trích dẫn mất ý nghĩa.
- **Lập chỉ mục là thao tác thay thế hoàn toàn**: collection cũ bị xoá trước khi tạo mới. Nếu lỗi xảy ra *sau* bước xoá (ví dụ lỗi khi tạo embedding), chỉ mục cũ sẽ mất và phải lập lại.
- Các tham số chỉnh trên sidebar (chunk, K, ngưỡng, provider, model) chỉ áp dụng cho từng request, không đổi giá trị mặc định trong `rag_core.py`.
- `evaluate.py --no-llm` đo Hit@K trên top-K thô, **không** áp dụng ngưỡng `MIN_SCORE`.
- Model Gemini mặc định trong code là `gemini-3.8-flash`, còn `.env.example` ghi ví dụ `gemini-2.5-flash`. Nếu Google báo model không tồn tại, đổi tên model trên giao diện hoặc đặt biến `GEMINI_MODEL`.
- `CLAUDE.md` mô tả `app.py` như là gọi `rag_core` trực tiếp; thực tế hiện nay `app.py` gọi qua backend `api.py` (phần README đã đúng).
- Lỗi thường gặp: PDF scan (cần OCR, ví dụ `ocrmypdf`); lỗi 429/quota (chờ hoặc dùng `--sleep`); Ollama không phản hồi (chạy `ollama serve`).
