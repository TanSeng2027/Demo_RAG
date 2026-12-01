# NOTE – Mô tả dự án Trợ lý tra cứu Sổ tay sinh viên (RAG)

Tài liệu ghi chú nội bộ: mô tả **toàn bộ quá trình xử lý** của hệ thống và **chức năng của từng file** trong thư mục dự án.

---

## 1. Tổng quan

Ứng dụng hỏi đáp trên file PDF *Sổ tay sinh viên* theo kỹ thuật **RAG (Retrieval-Augmented Generation)**:

1. Đọc PDF, tách theo **văn bản** (Quy chế, Quy định, Thông báo…) và **mục** ("Điều N", tiêu đề in hoa, "I. …"), cắt mỗi mục thành chunk theo **khoản**, chuyển mỗi đoạn thành vector (embedding) và lưu vào cơ sở dữ liệu vector **ChromaDB**.
2. Khi người dùng hỏi, hệ thống tìm các đoạn giống câu hỏi nhất, lấy thêm các đoạn cùng Điều, ghép vào prompt và gửi cho mô hình ngôn ngữ **Qwen 2.5 3B** chạy cục bộ qua Ollama. LLM chỉ được trả lời dựa trên các đoạn đó và phải **ghi nguồn (Điều …, trang X)**.
3. Nếu không có đoạn nào đủ liên quan, hệ thống **không gọi LLM** mà trả về câu cố định `"Sổ tay không đề cập nội dung này."` để tránh bịa đặt.

Ngoài chế độ có RAG, hệ thống còn có chế độ **không RAG** (hỏi thẳng LLM) và **so sánh cả hai** để làm minh hoạ cho seminar.

### Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Đọc PDF | PyMuPDF (`pymupdf` / `fitz`) |
| Embedding | `sentence-transformers` – mặc định `paraphrase-multilingual-MiniLM-L12-v2` (đa ngôn ngữ, giới hạn 128 token) |
| CSDL vector | ChromaDB (lưu bền vững tại `./chroma_db`, độ đo cosine) |
| LLM | **Cố định** `qwen2.5:3b` chạy cục bộ qua Ollama (không cần khoá API) |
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
 │     CLI      │                                                                └──► LLM: Ollama (qwen2.5:3b)
 └──────────────┘
```

- **`rag_core.py`** chứa toàn bộ logic RAG; các file khác chỉ là lớp vỏ gọi vào nó.
- **`app.py`** không import `rag_core`; nó chỉ gọi backend qua HTTP.
- **`evaluate.py`** import thẳng `rag_core`, chạy độc lập, không cần backend.

---

## 3. Quá trình xử lý chi tiết

### Pha 1 – Lập chỉ mục (indexing)

Kích hoạt khi bấm **"Lập chỉ mục"** trên giao diện (→ `POST /index`) hoặc chạy `evaluate.py --pdf ...`. Hàm chính: `rag_core.build_index()`.

| Bước | Hàm | Việc làm |
|---|---|---|
| 1. Đọc PDF | `extract_pages` | Lấy văn bản từng trang bằng PyMuPDF, chuẩn hoá Unicode NFC → `[{"page": 1, "text": ...}, ...]` (trang đánh số từ 1). |
| 2. Kiểm tra PDF scan | `is_scanned` | Nếu trung bình < 30 ký tự/trang → coi là ảnh scan, báo lỗi "cần OCR trước". |
| 3. Bỏ header/footer | `remove_repeated_lines` | Dòng ngắn (< 120 ký tự) xuất hiện trên > 40% số trang thì bị xoá; dòng chỉ chứa số trang cũng bị xoá. Khi so sánh, chữ số bị bỏ và khoảng trắng được gộp (`_normalize_line`), nên header trang chẵn "8 … SỔ TAY SINH VIÊN KHÓA 50" và trang lẻ "SỔ TAY … KHÓA 50 … 9" được coi là một. Bỏ qua nếu PDF < 4 trang. |
| 4. Tách mục | `build_sections` | Duyệt từng dòng. **Đầu văn bản** (quốc hiệu `DOC_START_RE` + loại văn bản `DOC_TYPE_RE` như "QUY CHẾ", dòng kế tiếp là tên văn bản) → đặt `doc` mới. **Mục mới** bắt đầu ở "Điều N." (`HEADING_RE`, bắt buộc có dấu `.`/`:` để không bắt nhầm câu "Điều 6 của Nghị định…"), "Chương/Phần" (`CHAPTER_RE`), mục La Mã "I. …" hoặc dòng tiêu đề in hoa. "Phần 1–4" (số Ả Rập) là phần lớn của sổ tay nên reset `doc`. Dòng chấm điền biểu mẫu bị bỏ. Mục chỉ có tiêu đề (ví dụ "Chương I …" ngay trước Điều 1) không được giữ. Mỗi mục có `section_id` duy nhất. |
| 5. Chia chunk | `split_section` / `make_chunks` | Tách mục thành **khoản** (dòng bắt đầu bằng "1.", "a)", "-", "–"…), dòng tiêu đề luôn đi cùng khoản đầu. Gói nhiều khoản liền nhau vào một chunk ≤ `CHUNK_WORDS` từ **và** ≤ giới hạn token của mô hình embedding; khoản quá dài thì cắt theo từ. `CHUNK_OVERLAP > 0`: chunk sau lặp lại khoản cuối của chunk trước (nếu còn chỗ). Chunk thứ 2 trở đi có tiền tố `"<tên mục> (tiếp): "`. Mỗi chunk ghi `page`, `page_end`, `section`, `section_id`, `doc`, `chapter`, `chunk_idx`. |
| 6. Ghi collection tạm | `build_index` | Tạo `so_tay_sv__building` (`hnsw:space = cosine`, `schema = INDEX_SCHEMA`), mã hoá theo lô 128 chunk, lưu `id = c<chunk_idx>`. Lỗi giữa chừng → xoá collection tạm, **chỉ mục cũ vẫn còn**. |
| 7. Thay chỉ mục | `build_index` | Xoá `so_tay_sv` cũ rồi đổi tên collection tạm thành `so_tay_sv`. |
| 8. Thống kê | `build_index` | Trả về `{pages, sections, chunks, too_long, token_limit}` (`too_long` luôn là 0 vì bước 5 đã chặn theo token). |

### Pha 2 – Hỏi đáp (question answering)

Kích hoạt khi gõ câu hỏi trên giao diện (→ `POST /ask`). Hàm chính: `rag_core.answer_with_rag()`.

1. **Truy xuất** (`retrieve`): embedding câu hỏi → truy vấn ChromaDB lấy top-K đoạn gần nhất (không mở rộng). Điểm tương đồng = `1 - khoảng cách cosine`.
2. **Lọc theo ngưỡng**: giữ các đoạn có `score >= max(min_score, top1 - REL_SCORE_GAP)` (mặc định 0.30 và 0.10).
3. **Mở rộng** (`expand_hits`): với tối đa `EXPAND_TOP_N` đoạn **đã đạt ngưỡng**, lấy thêm tối đa `EXPAND_MAX_CHUNKS` chunk cùng `section_id` (cùng Điều của cùng văn bản), ưu tiên chunk liền kề đoạn gốc.
4. **Ngân sách context**: đưa đoạn vào theo thứ tự ưu tiên tới khi đạt `MAX_CONTEXT_WORDS` từ; đoạn được đưa vào có `used = True`.
5. **Không có đoạn nào đạt ngưỡng** → trả ngay `NOT_FOUND_MSG`, **không gọi LLM** (`llm_called = False`).
6. **Ghép ngữ cảnh** (`build_context`): xếp các đoạn theo thứ tự trong tài liệu, gom theo mục; mỗi đoạn có nhãn `[Nguồn: <văn bản> – Điều …, trang X-Y]`.
7. **Ghép prompt** (`RAG_PROMPT`) với 5 quy tắc: chỉ dùng thông tin trong đoạn trích; nếu không có thì trả đúng câu `NOT_FOUND_MSG`; giữ nguyên số liệu; trả lời đủ mọi khoản; ghi nguồn `(Điều X, trang Y)` sau mỗi ý.
8. **Gọi LLM** (`call_llm`): Ollama `/api/chat`, model `qwen2.5:3b`, `temperature = 0.1`, `num_ctx = OLLAMA_NUM_CTX`. Lỗi (Ollama chưa chạy, chưa pull model, quá thời gian) được ném ra dưới dạng `LLMError`.
9. Trả về `(câu trả lời, hits, có gọi LLM hay không)`. `hits` = top-K (kể cả đoạn dưới ngưỡng, `used = False`) + các đoạn mở rộng đã dùng (`expanded = True`).

Chế độ **không RAG** (`answer_without_rag`) gửi nguyên câu hỏi cho LLM, không kèm đoạn trích nào.

---

## 4. Chức năng từng file

### 4.1. `rag_core.py` – Lõi RAG

Toàn bộ logic xử lý. Chia thành 6 phần:

**Cấu hình** (đọc biến môi trường **một lần lúc import**):

| Hằng số | Biến môi trường | Mặc định |
|---|---|---|
| `EMBED_MODEL_NAME` | `EMBED_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `CHROMA_DIR` | `CHROMA_DIR` | `./chroma_db` |
| `COLLECTION_NAME` | `COLLECTION_NAME` | `so_tay_sv` |
| `CHUNK_WORDS` | `CHUNK_WORDS` | 60 |
| `CHUNK_OVERLAP` | `CHUNK_OVERLAP` | 15 (0 = không chồng lấn) |
| `TOP_K` | `TOP_K` | 5 |
| `MIN_SCORE` | `MIN_SCORE` | 0.30 |
| `REL_SCORE_GAP` | `REL_SCORE_GAP` | 0.10 |
| `EXPAND_SECTIONS` | `EXPAND_SECTIONS` | `1` (bật) |
| `EXPAND_TOP_N` | `EXPAND_TOP_N` | 3 |
| `EXPAND_MAX_CHUNKS` | `EXPAND_MAX_CHUNKS` | 8 |
| `MAX_CONTEXT_WORDS` | `MAX_CONTEXT_WORDS` | 1500 |
| `LLM_MODEL` | – (cố định trong code) | `qwen2.5:3b` |
| `OLLAMA_URL` | `OLLAMA_URL` | `http://localhost:11434` |
| `OLLAMA_NUM_CTX` | `OLLAMA_NUM_CTX` | 8192 |
| `LLM_TIMEOUT` | `LLM_TIMEOUT` | 300 giây |

Cùng các hằng: `NOT_FOUND_MSG`, `INDEX_SCHEMA` (tăng khi đổi cách chia chunk → chỉ mục cũ bị báo lỗi thời), `HEADING_RE`, `CHAPTER_RE`, `ROMAN_RE`, `DOC_START_RE`, `DOC_TYPE_RE`, `KHOAN_RE`.

**Các hàm:**

| Nhóm | Hàm | Chức năng |
|---|---|---|
| 1. Đọc PDF | `extract_pages(pdf_path)` | Trích văn bản theo trang. |
| | `is_scanned(pages)` | Phát hiện PDF dạng ảnh scan. |
| | `_normalize_line(line)` | Chuẩn hoá dòng (chữ thường, bỏ số, gộp khoảng trắng) để so sánh. |
| | `remove_repeated_lines(pages, ratio=0.4)` | Loại header/footer lặp lại và dòng số trang. |
| 2. Chia chunk | `Section` (dataclass) | Một mục: `title`, `doc`, `chapter`, `kind`, `lines = [(dòng, trang), ...]`, `n_head`, `sid`. |
| | `build_sections(pages)` | Gom văn bản thành các mục (xem Pha 1, bước 4). |
| | `_section_units(section)` | Tách một mục thành các khoản. |
| | `split_section(section, max_words, overlap, token_len, token_limit)` | Gói khoản thành chunk, không vượt số từ/token. |
| | `make_chunks(pages, ...)` | Gộp hai bước trên cho toàn bộ tài liệu, gán `chunk_idx`. |
| 3. Embedding + Chroma | `get_embed_model()` / `get_chroma()` | Nạp mô hình / tạo `PersistentClient` một lần (singleton, có khoá cho đa luồng). |
| | `embed(texts)` | Mã hoá văn bản thành vector đã chuẩn hoá. |
| | `build_index(pdf_path, ...)` | Toàn bộ Pha 1, trả về thống kê. |
| | `index_size()` | Số chunk đang có trong collection (0 nếu chưa có). |
| | `index_is_current()` | `False` nếu chỉ mục tạo bằng `INDEX_SCHEMA` cũ. |
| 4. Truy xuất | `retrieve(question, k)` | Top-K thuần, trả về `id, text, page, page_end, section, doc, section_id, chunk_idx, score, expanded, used`. |
| | `expand_hits(seeds, exclude_ids)` | Lấy thêm chunk cùng mục với các đoạn gốc. |
| | `page_label(hit)` / `source_label(hit)` | Nhãn "trang 5-6" / "<văn bản> – Điều …". |
| 5. LLM | `call_llm(prompt, temperature)` | Gọi Ollama `/api/chat` với `qwen2.5:3b`; lỗi → `LLMError` kèm hướng dẫn sửa. |
| 6. Hỏi đáp | `build_context(hits)` | Ghép các đoạn kèm nhãn nguồn. |
| | `answer_with_rag(question, k, min_score)` | Toàn bộ Pha 2; ghi log thời gian truy xuất và thời gian LLM. |
| | `answer_without_rag(question)` | Hỏi thẳng LLM, không có ngữ cảnh. |

### 4.2. `api.py` – Backend FastAPI

Lớp HTTP bọc quanh `rag_core`. Chạy: `uvicorn api:app --reload --port 8000`. Tài liệu Swagger tự sinh ở `http://localhost:8000/docs`.

- **Khởi động** (`lifespan`): nạp sẵn mô hình embedding để request đầu không bị chậm; cảnh báo nếu chỉ mục đã lỗi thời.
- **CORS**: cho phép mọi nguồn (`*`), đổi được qua biến `CORS_ORIGINS`.
- **Khoá lập chỉ mục** (`_index_lock`): chỉ cho một lần lập chỉ mục chạy tại một thời điểm; trong lúc đó `/ask` (chế độ có RAG) và `/index` mới đều trả lỗi 409.
- **`_last_stats`**: lưu thống kê lần lập chỉ mục gần nhất (chỉ trong bộ nhớ, mất khi khởi động lại server).

**Schema (Pydantic):** `Hit`, `AskRequest`, `AskResponse`, `IndexResponse`, `StatusResponse`.

**Các endpoint:**

| Phương thức | Đường dẫn | Chức năng | Lỗi có thể trả về |
|---|---|---|---|
| GET | `/health` | Trả `{"status": "ok"}`; `run.ps1` dùng để chờ backend sẵn sàng. | – |
| GET | `/config` | Tham số mặc định (chunk, K, ngưỡng, `llm_model`, mô hình embedding) để giao diện hiển thị. | – |
| GET | `/index/status` | `ready` (đã có chỉ mục chưa), `chunks`, `indexing` (đang lập chỉ mục không), `outdated` (chỉ mục lỗi thời, cần lập lại), `last_stats`. | – |
| POST | `/index` | Nhận file PDF (form-data: `file`, `chunk_words` 20–400, `chunk_overlap` 0–200) và lập chỉ mục. | 400: không phải PDF / overlap ≥ chunk / PDF scan; 409: đang lập chỉ mục |
| POST | `/ask` | JSON: `question` (1–1000 ký tự), `mode` = `rag` / `no_rag` / `compare`, `top_k` 1–20, `min_score` 0–1. Mỗi `hit` có thêm `doc`, `expanded`, `used`. | 409: chưa có chỉ mục / đang lập chỉ mục; 502: lỗi gọi LLM (Ollama chưa chạy, chưa pull model, quá thời gian…) |

**Quy trình `/index`:** ghi file tải lên vào `data/so_tay.pdf.uploading` → lập chỉ mục từ file tạm → thành công thì đổi tên thành `data/so_tay.pdf` (**ghi đè** file cũ); thất bại thì xoá file tạm.

### 4.3. `app.py` – Giao diện Streamlit

Chạy: `streamlit run app.py` (cần backend chạy trước). Địa chỉ backend lấy từ biến `API_URL` (mặc định `http://localhost:8000`).

- **`api(method, path, ...)`**: hàm gọi HTTP dùng chung, trả `(dữ liệu, thông báo lỗi)`; dịch lỗi kết nối, timeout, lỗi kiểm tra dữ liệu của FastAPI thành câu tiếng Việt dễ đọc.
- **`get_config()`**: lấy `/config`, cache 60 giây. Nếu không kết nối được backend thì hiện lỗi và dừng trang.
- **Thanh bên (sidebar)** gồm 4 phần:
  1. *Tài liệu*: tải PDF, chỉnh "Từ / chunk" và "Chồng lấn", nút **Lập chỉ mục** (timeout 30 phút). Hiển thị trạng thái chỉ mục, cảnh báo nếu chỉ mục lỗi thời hoặc có đoạn vượt giới hạn token.
  2. *Mô hình ngôn ngữ*: chỉ hiển thị `qwen2.5:3b` (cố định, không chọn được).
  3. *Truy xuất*: thanh trượt K (1–15) và ngưỡng tương đồng.
  4. *Chế độ*: Có RAG / Không RAG / So sánh cả hai; nút xoá lịch sử.
- **Khu vực chính**: khung chat. Lịch sử lưu trong `st.session_state.messages`.
  - `render_answer`: chế độ so sánh hiển thị hai cột "Không RAG" và "Có RAG".
  - `show_sources`: mục mở rộng liệt kê các đoạn trích (văn bản › Điều, trang, điểm tương đồng); đoạn mở rộng ghi "bổ sung cùng mục", đoạn không được gửi cho LLM ghi "dưới ngưỡng, không dùng" (dựa vào cờ `used` từ backend).
  - Dưới mỗi câu trả lời: provider · model · thời gian xử lý.

### 4.4. `evaluate.py` – Đánh giá

Script dòng lệnh lấy số liệu cho **Chương 5** của báo cáo. Gọi `rag_core` trực tiếp.

**Tham số:**

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--pdf` | – | Nếu có: lập chỉ mục lại từ file này trước khi đánh giá |
| `--questions` | `questions.csv` | Bộ câu hỏi |
| `--out` | `results.csv` | File kết quả |
| `--k` | `TOP_K` | Số đoạn truy xuất |
| `--min-score` | `MIN_SCORE` | Ngưỡng |
| `--no-llm` | tắt | Chỉ đo bộ truy xuất, không gọi LLM |
| `--sleep` | 0 | Nghỉ giữa các câu (giây) |

LLM luôn là `qwen2.5:3b` qua Ollama. Nếu Ollama lỗi, script dừng ngay kèm hướng dẫn. Chỉ mục lỗi thời → script yêu cầu chạy lại với `--pdf`.

**Với mỗi câu hỏi:**
- Chạy RAG và không RAG (trừ khi `--no-llm`), đo thời gian từng chế độ.
- Ghi các trang được truy xuất và điểm của đoạn top-1.
- **Hit@K** (`page_hit`): đúng nếu có ít nhất một đoạn trong top-K phủ `expected_page` (trong khoảng `page`–`page_end`). Chỉ tính top-K của tìm kiếm vector, **không** tính các đoạn mở rộng cùng mục.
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

1. Kiểm tra Ollama (`OLLAMA_URL`, mặc định `http://localhost:11434`): cảnh báo nếu không kết nối được hoặc chưa có model `qwen2.5:3b`.
2. Dùng Python trong `.venv` nếu có, không thì dùng `python` hệ thống.
3. Khởi động backend `uvicorn api:app --port 8000` ở nền.
4. Gọi `/health` mỗi 2 giây (tối đa ~10 phút) để chờ backend nạp xong mô hình embedding.
5. Chạy Streamlit; khi tắt Streamlit (Ctrl+C) thì tự dừng backend.

### 4.7. Các file khác

| File / thư mục | Chức năng |
|---|---|
| `requirements.txt` | Thư viện: pymupdf, sentence-transformers, chromadb, streamlit, requests, fastapi, uvicorn[standard], python-multipart (cần cho upload form-data). |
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

# Cài Ollama (https://ollama.com) rồi tải model (một lần)
ollama pull qwen2.5:3b

# Cách 1: một lệnh
.\run.ps1

# Cách 2: hai cửa sổ
uvicorn api:app --reload --port 8000     # cửa sổ 1
streamlit run app.py                     # cửa sổ 2

# Đánh giá
python evaluate.py --pdf data/so_tay.pdf --questions questions.csv
python evaluate.py --questions questions.csv --no-llm
```

- Giao diện: http://localhost:8501
- Swagger API: http://localhost:8000/docs
- Lần chạy đầu tải mô hình embedding khoảng 470 MB.
- Lần gọi LLM đầu tiên chậm (~1 phút) vì Ollama phải nạp model vào bộ nhớ; các lần sau vài giây. Model được giữ trong bộ nhớ 30 phút (`keep_alive`).

---

## 6. Lưu ý và điểm cần nhớ

- **Thay đổi `NOT_FOUND_MSG` hoặc `RAG_PROMPT` ảnh hưởng tới đánh giá**, vì `evaluate.py` nhận diện câu từ chối bằng cách so khớp đúng chuỗi này.
- **Đổi mô hình embedding** (ví dụ `EMBED_MODEL=BAAI/bge-m3`, tốt hơn cho tiếng Việt nhưng nặng hơn) thì **bắt buộc lập chỉ mục lại**.
- **Giới hạn 128 token** của MiniLM: bộ chia chunk đã tự chặn theo token nên không chunk nào bị cắt cụt khi mã hoá.
- **Đổi cách chia chunk hoặc metadata** trong `rag_core.py` thì tăng `INDEX_SCHEMA`; giao diện và `evaluate.py` sẽ báo chỉ mục lỗi thời để lập lại.
- Nếu sổ tay đánh mục kiểu khác "Điều N" (ví dụ "1.2."), phải sửa `HEADING_RE` trong `rag_core.py`; nếu không, nguồn trích dẫn chỉ còn theo tiêu đề in hoa.
- **Lập chỉ mục là thao tác thay thế hoàn toàn** nhưng an toàn: chỉ mục mới được ghi vào collection tạm, xong mới thay collection cũ.
- Các tham số chỉnh trên sidebar (chunk, K, ngưỡng) chỉ áp dụng cho từng request, không đổi giá trị mặc định trong `rag_core.py`.
- `evaluate.py` đo Hit@K trên top-K thô, **không** áp dụng ngưỡng `MIN_SCORE` và không tính đoạn mở rộng.
- Qwen 2.5 3B là model nhỏ: đôi khi trả lời thiếu ý hoặc lẫn giữa hai quy chế giống nhau (đại học và cao đẳng Mầm non). Nhãn nguồn có tên văn bản để giảm nhầm lẫn này.
- `CLAUDE.md` mô tả `app.py` như là gọi `rag_core` trực tiếp; thực tế hiện nay `app.py` gọi qua backend `api.py` (phần README đã đúng).
- Lỗi thường gặp: PDF scan (cần OCR, ví dụ `ocrmypdf`); Ollama không phản hồi (mở Ollama hoặc chạy `ollama serve`); thiếu model (`ollama pull qwen2.5:3b`).
