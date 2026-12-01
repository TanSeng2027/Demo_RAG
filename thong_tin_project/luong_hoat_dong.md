# Luồng hoạt động – Trợ lý tra cứu Sổ tay sinh viên (RAG + Qwen 2.5 3B)

![Sơ đồ luồng hoạt động](luong_hoat_dong.png)

> Sơ đồ có hai bản: `luong_hoat_dong.svg` (vector, phóng to không vỡ) và `luong_hoat_dong.png` (chèn vào slide/Word).
> Các con số trong tài liệu này lấy từ lần lập chỉ mục thật với file `SO_TAY_SINH_VIEN_K50.pdf`.

---

## 1. Ý tưởng chung

Mô hình ngôn ngữ (LLM) như Qwen không biết nội dung Sổ tay sinh viên của trường. Nếu hỏi thẳng, nó sẽ trả lời theo kiến thức chung hoặc bịa. **RAG (Retrieval-Augmented Generation)** giải quyết bằng cách:

1. **Retrieval – truy xuất:** tìm trong sổ tay những đoạn văn liên quan nhất tới câu hỏi.
2. **Augmented – bổ sung:** dán các đoạn đó vào prompt làm "tài liệu tham khảo".
3. **Generation – sinh:** yêu cầu Qwen chỉ trả lời dựa trên các đoạn đó và ghi rõ nguồn (Điều, trang).

Hệ thống chạy qua hai pha:

| Pha | Khi nào chạy | Đầu vào → đầu ra |
|---|---|---|
| **Pha 1 – Lập chỉ mục** | Một lần cho mỗi file PDF | PDF → 2006 đoạn văn đã mã hoá thành vector, lưu trong ChromaDB |
| **Pha 2 – Hỏi đáp** | Mỗi lần người dùng hỏi | Câu hỏi → các đoạn liên quan → câu trả lời có trích nguồn |

---

## 2. Kiến trúc hệ thống

| Thành phần | Vai trò |
|---|---|
| **Streamlit – `app.py`** (cổng 8501) | Giao diện web: tải PDF, đặt câu hỏi, chọn chế độ, hiển thị câu trả lời và nguồn. Không xử lý RAG, chỉ gọi API. |
| **FastAPI – `api.py`** (cổng 8000) | Backend nhận yêu cầu HTTP, kiểm tra dữ liệu đầu vào, khoá khi đang lập chỉ mục, gọi `rag_core`. |
| **`rag_core.py`** | Lõi xử lý: đọc PDF, tách mục, chia chunk, embedding, truy xuất, ghép prompt, gọi LLM. |
| **SentenceTransformer** (`paraphrase-multilingual-MiniLM-L12-v2`) | Biến văn bản tiếng Việt thành vector 384 chiều để so sánh ngữ nghĩa. Chạy ngay trên máy. |
| **ChromaDB** (`./chroma_db`) | Cơ sở dữ liệu vector: lưu 2006 đoạn văn kèm vector và metadata (trang, Điều, tên văn bản). |
| **Ollama + `qwen2.5:3b`** (cổng 11434) | Mô hình ngôn ngữ chạy cục bộ, không cần Internet hay khoá API. |
| **`evaluate.py`** | Công cụ đo chất lượng truy xuất (Hit@K), gọi thẳng `rag_core` không qua API. |

Giao diện và backend nói chuyện qua HTTP/JSON, nên có thể thay giao diện khác (web, mobile) mà không cần sửa phần RAG.

---

## 3. Pha 1 – Lập chỉ mục

### ① Tải PDF lên
Người dùng chọn file PDF ở thanh bên trái và bấm **"Lập chỉ mục"**. Giao diện gửi `POST /index` kèm hai tham số: **số từ tối đa mỗi chunk (60)** và **số từ chồng lấn (15)**.
Backend kiểm tra file có đuôi `.pdf`, độ chồng lấn nhỏ hơn số từ, rồi **khoá** để không có hai lần lập chỉ mục chạy cùng lúc. File được lưu tạm là `data/so_tay.pdf.uploading`.

### ② Trích xuất văn bản – `extract_pages()`
Thư viện PyMuPDF đọc chữ của từng trang. Văn bản được chuẩn hoá Unicode dạng NFC, vì cùng một chữ có dấu như "ộ" có thể được mã hoá theo hai cách khác nhau, nếu không chuẩn hoá thì máy coi là hai chữ khác nhau.
Nếu trung bình mỗi trang có dưới 30 ký tự, PDF bị coi là **ảnh scan** và hệ thống báo lỗi "cần OCR".
→ Kết quả: **220 trang**.

### ③ Làm sạch – `remove_repeated_lines()`
Mỗi trang sổ tay có header/footer kiểu "SỔ TAY SINH VIÊN … KHÓA 50" kèm số trang. Những dòng này lặp lại trên hầu hết các trang và gây nhiễu khi tìm kiếm.
Hàm đếm số trang mà mỗi dòng xuất hiện (sau khi bỏ chữ số). Dòng nào xuất hiện ở **hơn 40% số trang** thì bị xoá. Dòng chỉ chứa số trang cũng bị xoá.

### ④ Tách mục – `build_sections()`
Đây là bước quan trọng nhất của Pha 1. Sổ tay gộp **nhiều văn bản** (Quy chế đào tạo đại học, Quy chế đào tạo cao đẳng, Quy định công tác sinh viên, Thông báo…), và văn bản nào cũng đánh số lại từ Điều 1. Một **máy trạng thái** đọc lần lượt từng dòng và mở **mục** mới khi gặp:

- **Đầu văn bản:** quốc hiệu "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", sau đó là loại văn bản (QUY CHẾ, QUY ĐỊNH, THÔNG BÁO…). Dòng ngay sau loại văn bản là tên văn bản.
- **"Điều N."**: có dấu chấm hoặc hai chấm, để không bắt nhầm câu dẫn chiếu kiểu "theo Điều 6 của Nghị định…".
- **"Chương …" / "Phần …"**.
- **Tiêu đề in hoa** (ví dụ "NHỮNG QUY ĐỊNH CHUNG") hoặc mục La Mã "I. …".

Mỗi mục nhớ thêm **tên văn bản chứa nó**. Nhờ vậy hai "Điều 12" của hai quy chế khác nhau vẫn phân biệt được. Dòng chấm để điền biểu mẫu ("…………") bị loại.
→ Kết quả: **286 mục**. "Mục" gồm Điều, tiêu đề và đầu văn bản. Đây **không** phải số Điều; số Điều lớn nhất trong sổ tay chỉ là 40.

### ⑤ Chia chunk – `split_section()`
Mô hình embedding chỉ đọc được **tối đa 128 token**; phần dài hơn bị cắt bỏ âm thầm. Vì vậy mỗi mục phải được chia nhỏ:

- Mục được cắt theo **khoản**: dòng bắt đầu bằng `1.`, `1.2.`, `a)`, `-`, `•`…, để không chẻ đôi một điều kiện.
- Các khoản liền nhau được **gói tham lam** vào một chunk sao cho **≤ 60 từ và ≤ 126 token**. Khoản dài hơn giới hạn thì cắt theo từ.
- **Chồng lấn:** chunk sau lặp lại khoản cuối của chunk trước, để câu nằm ở ranh giới không bị mất ngữ cảnh.
- Từ chunk thứ hai trở đi có **tiền tố** `"<tên Điều> (tiếp): "`. Nhờ đó đoạn "3. Sinh viên bị buộc thôi học…" vẫn biết mình thuộc Điều nào.
- Mỗi chunk lưu kèm: `page`, `page_end`, `section` (tên Điều), `section_id`, `doc` (tên văn bản), `chunk_idx`.

→ Kết quả: **2006 chunk**, không chunk nào vượt giới hạn token.

### ⑥ Embedding – `embed()`
Mỗi chunk được mô hình `paraphrase-multilingual-MiniLM-L12-v2` biến thành **vector 384 chiều**, xử lý theo lô 128 chunk. Vector được chuẩn hoá độ dài về 1, nên độ tương đồng cosine chính là tích vô hướng. Hai đoạn có nghĩa gần nhau thì có vector gần nhau, dù dùng từ khác nhau.

### ⑦ Lưu ChromaDB – `build_index()`
Vector, văn bản và metadata được ghi vào collection **tạm** `so_tay_sv__building` (khoảng cách cosine, `schema = 2`). Khi ghi xong mới **xoá collection cũ và đổi tên** collection tạm thành `so_tay_sv`.
→ Nếu lỗi giữa chừng, chỉ mục đang dùng vẫn còn nguyên, người dùng vẫn hỏi được.
→ `schema` là số phiên bản cách chia chunk. Nếu code đổi cách chia mà chỉ mục còn là bản cũ, giao diện sẽ cảnh báo "cần lập chỉ mục lại".

### ⑧ Hoàn tất
File tạm được đổi tên thành `data/so_tay.pdf`, khoá được mở, và backend trả thống kê về giao diện: **220 trang · 286 mục · 2006 đoạn**.

---

## 4. Pha 2 – Hỏi đáp

### ① Người dùng đặt câu hỏi
Trên giao diện, người dùng nhập câu hỏi và chọn:
- **K**: số đoạn truy xuất, mặc định 5.
- **Ngưỡng tương đồng tối thiểu**: mặc định 0,30.
- **Chế độ**: *Có RAG*, *Không RAG*, hoặc *So sánh cả hai*.

Giao diện gửi `POST /ask {question, mode, top_k, min_score}`.

### ② Kiểm tra
Backend từ chối với **HTTP 409** nếu chưa có chỉ mục hoặc đang lập chỉ mục.

**Rẽ nhánh theo chế độ:**
- *Không RAG*: câu hỏi được gửi **thẳng** cho Qwen, không kèm đoạn trích nào. Chế độ này dùng để minh hoạ việc LLM tự trả lời thì dễ bịa.
- *So sánh*: chạy cả nhánh RAG lẫn nhánh không RAG để đặt hai câu trả lời cạnh nhau.
- *Có RAG*: đi tiếp các bước dưới đây.

### ③ Embedding câu hỏi
Câu hỏi được mã hoá bằng **cùng mô hình MiniLM** thành vector 384 chiều. Phải dùng cùng mô hình thì vector câu hỏi và vector chunk mới so sánh được với nhau.

### ④ Truy xuất top-K – `retrieve()`
ChromaDB tìm **K chunk có vector gần nhất** bằng chỉ mục HNSW, nên không phải so với cả 2006 chunk. Điểm của mỗi chunk là
`score = 1 − khoảng cách cosine`, càng gần 1 càng giống câu hỏi.

### ⑤ Lọc theo ngưỡng
```
ngưỡng = max(MIN_SCORE = 0,30 ; score_cao_nhất − 0,10)
```
- **Ngưỡng tuyệt đối (0,30)** loại câu hỏi không liên quan gì tới sổ tay.
- **Ngưỡng tương đối (cách đoạn tốt nhất không quá 0,10)** loại các đoạn "lạc đề" lọt vào top-K chỉ vì K cố định.

Đoạn dưới ngưỡng vẫn được trả về để hiển thị, nhưng gắn `used = false` và không đưa cho LLM.

**Nếu không còn đoạn nào đạt ngưỡng**, hệ thống trả lời ngay **"Sổ tay không đề cập nội dung này."** và **không gọi LLM**. Cách này vừa nhanh vừa không bịa. Ví dụ: "Cách nấu phở bò ngon?" chỉ đạt score cao nhất 0,23 < 0,30.

Đây là **lớp chặn thứ nhất**. Có những câu ngoài phạm vi vẫn vượt ngưỡng vì trùng từ ngữ với sổ tay. Ví dụ, "Điều 286 là gì?" đạt 0,46 nhờ chữ "Điều" xuất hiện khắp sổ tay, dù sổ tay chỉ có tới Điều 40. Những câu như vậy được **lớp chặn thứ hai** xử lý: quy tắc 2 trong prompt (bước ⑧) buộc Qwen trả lời "Sổ tay không đề cập nội dung này." khi đoạn trích không chứa thông tin cần hỏi.

### ⑥ Mở rộng cùng Điều – `expand_hits()`
Vì mỗi chunk chỉ khoảng 60 từ, câu hỏi thường chỉ khớp **một khoản** của Điều. Trong khi đó câu trả lời đúng cần **cả Điều**, ví dụ đủ 4 điều kiện a, b, c, d.
Từ **3 đoạn đạt ngưỡng đầu tiên**, hệ thống lấy thêm **tối đa 8 chunk có cùng `section_id`** (cùng Điều/mục), ưu tiên chunk liền trước và liền sau rồi xa dần. Các đoạn này được gắn `expanded = true`.

### ⑦ Ghép ngữ cảnh – `build_context()`
Hệ thống lần lượt lấy các đoạn đạt ngưỡng, rồi tới các đoạn mở rộng, cho tới khi đủ **1500 từ**. Giới hạn này giữ cho prompt không phình quá sức Qwen 3B. Đoạn được chọn gắn `used = true`.
Sau đó các đoạn được **xếp lại theo thứ tự trong tài liệu**: gom theo mục, mục chứa đoạn điểm cao nhất đứng trước. Mỗi đoạn có nhãn:
```
[Nguồn: QUY CHẾ Đào tạo trình độ đại học – Điều 12. Xử lý kết quả học tập..., trang 21]
```

### ⑧ Tạo prompt
- **System prompt:** "Bạn là trợ lý tra cứu Sổ tay sinh viên. Trả lời ngắn gọn, chính xác bằng tiếng Việt."
- **Prompt RAG** gồm 5 quy tắc bắt buộc, theo sau là các đoạn trích và câu hỏi:
  1. Chỉ dùng thông tin trong đoạn trích, không dùng kiến thức bên ngoài.
  2. Không có thông tin thì trả lời đúng câu "Sổ tay không đề cập nội dung này."
  3. Giữ nguyên con số, mốc thời gian, điều kiện.
  4. Liệt kê **đủ** mọi khoản/điều kiện liên quan.
  5. Cuối mỗi ý ghi nguồn ngắn gọn dạng **(Điều X, trang Y)**.

### ⑨ Sinh câu trả lời – `call_llm()`
Backend gọi `POST http://localhost:11434/api/chat` của Ollama với model `qwen2.5:3b`:

| Tham số | Giá trị | Lý do |
|---|---|---|
| `temperature` | 0,1 | Trả lời ổn định, ít "sáng tạo" |
| `num_ctx` | 8192 token | Mặc định của Ollama quá nhỏ, sẽ cắt mất đoạn trích |
| `keep_alive` | 30 phút | Giữ model trong RAM, câu sau không phải nạp lại |
| timeout | 300 giây | Tránh treo nếu máy quá chậm |

Câu đầu tiên mất khoảng **1 phút** vì phải nạp model vào bộ nhớ. Các câu sau mất khoảng **3–6 giây**.
Nếu Ollama chưa chạy, chưa tải model hoặc quá thời gian, hệ thống báo lỗi rõ ràng (**HTTP 502**) thay vì treo.

### ⑩ Trả kết quả
Backend trả JSON gồm câu trả lời, danh sách đoạn (văn bản, điểm, trang, cờ `expanded`/`used`) và thời gian xử lý. Giao diện hiển thị câu trả lời và bên dưới là **danh sách nguồn** để người dùng tự kiểm chứng. Đoạn mở rộng được ghi chú "bổ sung cùng mục", đoạn dưới ngưỡng được ghi chú "dưới ngưỡng, không dùng".

---

## 5. Ví dụ chạy thật

**Câu hỏi:** *"Sinh viên bị cảnh báo học vụ khi nào?"*

**Bước ④ – top-5 truy xuất được:**

| Chunk | Score | Nguồn | Trang |
|---|---|---|---|
| c183 | 0,768 | Quy chế đào tạo **đại học** – Điều 13 (vừa làm vừa học) | 22 |
| c450 | 0,768 | Quy chế đào tạo **cao đẳng** – Điều 13 (vừa làm vừa học) | 47 |
| c175 | 0,766 | Quy chế đào tạo **đại học** – Điều 12 (chính quy) | 21 |
| c442 | 0,766 | Quy chế đào tạo **cao đẳng** – Điều 12 (chính quy) | 46 |
| c454 | 0,755 | Quy chế đào tạo **cao đẳng** – Điều 13 (tiếp): "3. Sinh viên bị buộc thôi học…" | 47 |

**Bước ⑤:** ngưỡng = max(0,30 ; 0,768 − 0,10) = **0,668**, nên cả 5 đoạn đều đạt.

**Bước ⑥:** từ 3 đoạn đầu (c183, c450, c175), hệ thống lấy thêm 8 chunk liền kề cùng Điều: c184, c185, c186 (trang 22), c451, c452, c453 (trang 47), c176, c177 (trang 21). Nhờ vậy Qwen nhận được **trọn các khoản** của Điều 12 và Điều 13, chứ không chỉ câu mở đầu.

**Nhận xét cho thuyết trình:**
- Nhãn `[Nguồn: <văn bản> – <Điều>]` giúp Qwen và người đọc phân biệt hai Điều 12 trùng nội dung của quy chế đại học và quy chế cao đẳng. Đây là lý do bước ④ của Pha 1 phải nhớ tên văn bản.
- Điểm của các đoạn rất sát nhau (0,755–0,768). Mô hình embedding nhỏ khó phân biệt "chính quy" với "vừa làm vừa học", nên bước mở rộng và nhãn nguồn rất quan trọng để LLM chọn đúng.

---

## 6. Tham số cấu hình chính

Các tham số đặt bằng biến môi trường; mô hình LLM thì cố định trong code.

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `CHUNK_WORDS` | 60 | Số từ tối đa mỗi chunk |
| `CHUNK_OVERLAP` | 15 | Số từ chồng lấn tối đa giữa hai chunk |
| `TOP_K` | 5 | Số đoạn truy xuất |
| `MIN_SCORE` | 0,30 | Ngưỡng tương đồng tuyệt đối |
| `REL_SCORE_GAP` | 0,10 | Khoảng cách tối đa so với đoạn tốt nhất |
| `EXPAND_TOP_N` / `EXPAND_MAX_CHUNKS` | 3 / 8 | Số đoạn gốc được mở rộng / số chunk lấy thêm |
| `MAX_CONTEXT_WORDS` | 1500 | Ngân sách từ của ngữ cảnh đưa cho LLM |
| `OLLAMA_NUM_CTX` | 8192 | Cửa sổ ngữ cảnh của Qwen |
| `LLM_TIMEOUT` | 300 | Số giây tối đa chờ Qwen |

---

## 7. Đánh giá – `evaluate.py`

- Đọc bộ câu hỏi `questions.csv`. Mỗi câu nên có `expected_page` là trang chứa đáp án đúng.
- Với mỗi câu, gọi `retrieve()` lấy top-K rồi tính **Hit@K**: có ít nhất một đoạn nằm đúng trang mong đợi hay không. Đoạn mở rộng không được tính.
- Tuỳ chọn gọi `answer_with_rag()` để lấy câu trả lời của Qwen. Toàn bộ kết quả ghi ra `results.csv`.
- `--no-llm`: chỉ đo bộ truy xuất, chạy nhanh, không cần Ollama.

**`evaluate.py` đo giai đoạn nào của mô hình?**

`evaluate.py` không phải một bước trong luồng hỏi đáp. Nó **chạy sau Pha 1**, vì cần chỉ mục đã lập sẵn, rồi **chạy lại Pha 2** cho cả bộ câu hỏi, mỗi chỉ số đo một đoạn của luồng:

| Chỉ số | Đo giai đoạn | Ý nghĩa |
|---|---|---|
| **Hit@K** | Chỉ bước ④ của Pha 2 (`retrieve`), trước khi lọc ngưỡng và mở rộng | Bộ truy xuất có tìm **đúng trang** chứa đáp án không |
| **rag_answer** (chấm tay 1/0) | Toàn bộ Pha 2, từ bước ③ đến ⑩ | Câu trả lời cuối cùng có đúng không. Có thể sai dù Hit = 1, nếu Qwen đọc sai đoạn trích |
| **no_rag_answer** (chấm tay 1/0) | Chỉ bước ⑨, Qwen không có đoạn trích | Mốc so sánh: LLM tự trả lời thì đúng được bao nhiêu |
| **Từ chối câu ngoài phạm vi** | Bước ⑤ (lọc ngưỡng) cùng quy tắc 2 của prompt ở bước ⑧ | Hệ thống có biết nói "không đề cập" thay vì bịa không |
| **Thời gian** | Toàn bộ Pha 2 so với chỉ gọi LLM | Chi phí thời gian mà RAG thêm vào |

Khi đọc kết quả, so Hit với rag_correct để biết lỗi nằm ở đâu:

- Hit = 0 → **lỗi truy xuất**: cần sửa cách chia chunk, đổi mô hình embedding, hoặc tăng K.
- Hit = 1 nhưng rag_correct = 0 → **lỗi sinh câu trả lời**: Qwen 3B đọc sai hoặc bỏ sót đoạn trích.

---

## 8. Giới hạn đã biết

| Giới hạn | Nguyên nhân | Ví dụ |
|---|---|---|
| Hỏi theo **số Điều** cho kết quả kém | Embedding tìm theo nghĩa, gần như không phân biệt "Điều 12" với "Điều 21". Nhiều văn bản trùng số Điều. | "Điều 5 là gì?" mơ hồ vì có 10 Điều 5 |
| **Khác từ ngữ** với sổ tay | Mô hình nhỏ chưa chắc hiểu từ đồng nghĩa | Hỏi "đuổi học", sổ tay dùng "buộc thôi học" |
| Qwen 3B đôi khi **tóm tắt thiếu** hoặc nhầm điều kiện | Mô hình nhỏ (3 tỉ tham số) | Nên đối chiếu với danh sách nguồn bên dưới câu trả lời |
| PDF **scan** không đọc được | Không có lớp chữ | Cần OCR trước khi lập chỉ mục |
