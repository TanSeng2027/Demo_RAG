"""
rag_core.py - Lõi RAG cho ứng dụng tra cứu Sổ tay sinh viên.

Luồng xử lý:
  Pha 1 (lập chỉ mục): PDF -> trích xuất văn bản theo trang -> làm sạch
                        -> chia chunk theo "Điều" -> embedding -> ChromaDB
  Pha 2 (hỏi đáp):     câu hỏi -> embedding -> tìm top-K -> ghép prompt -> LLM
"""

import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field

try:
    import pymupdf as fitz  # PyMuPDF (tên mới)
except ImportError:
    import fitz  # PyMuPDF bản cũ
import chromadb
from sentence_transformers import SentenceTransformer

# ============================================================
# CẤU HÌNH (có thể ghi đè bằng biến môi trường)
# ============================================================
EMBED_MODEL_NAME = os.getenv(
    "EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "so_tay_sv")

CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "80"))      # số từ tối đa mỗi chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "20"))  # số từ chồng lấn
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.30"))      # ngưỡng độ tương đồng cosine

DEFAULT_MODELS = {
    "gemini": os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
    "openai": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    "ollama": os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
}
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "60"))   # giây tối đa cho mỗi lần gọi LLM

NOT_FOUND_MSG = "Sổ tay không đề cập nội dung này."

# Tiêu đề kiểu "Điều 12." / "Điều 12:" / "ĐIỀU 12 -" ở đầu dòng
HEADING_RE = re.compile(r"^\s*(Điều|ĐIỀU)\s+\d+[a-zA-Z]?\s*[\.:\-–]?", re.UNICODE)
# Tiêu đề chương / mục lớn (giữ lại làm ngữ cảnh)
CHAPTER_RE = re.compile(r"^\s*(Chương|CHƯƠNG|PHẦN|Phần)\s+[IVXLC\d]+", re.UNICODE)


# ============================================================
# 1. ĐỌC PDF
# ============================================================
def extract_pages(pdf_path):
    """Trả về list[{"page": số trang (bắt đầu từ 1), "text": nội dung}]."""
    pages = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            pages.append({"page": i, "text": page.get_text("text")})
    return pages


def is_scanned(pages, min_chars_per_page=30):
    """PDF scan (ảnh) gần như không trích được chữ."""
    if not pages:
        return True
    total = sum(len(p["text"].strip()) for p in pages)
    return total / len(pages) < min_chars_per_page


def _normalize_line(line):
    # Bỏ số để "Trang 3" và "Trang 4" được xem là cùng một dòng lặp
    return re.sub(r"\d+", "#", line.strip().lower())


def remove_repeated_lines(pages, ratio=0.5):
    """Loại header/footer: dòng ngắn xuất hiện trên > ratio số trang."""
    if len(pages) < 4:
        return pages
    counter = Counter()
    for p in pages:
        seen = {_normalize_line(l) for l in p["text"].splitlines() if l.strip()}
        counter.update(seen)
    threshold = len(pages) * ratio
    repeated = {l for l, c in counter.items() if c > threshold and len(l) < 120}

    cleaned = []
    for p in pages:
        lines = [l for l in p["text"].splitlines()
                 if l.strip() and _normalize_line(l) not in repeated]
        cleaned.append({"page": p["page"], "text": "\n".join(lines)})
    return cleaned


# ============================================================
# 2. CHIA CHUNK THEO CẤU TRÚC "ĐIỀU"
# ============================================================
@dataclass
class Section:
    title: str
    chapter: str
    words: list = field(default_factory=list)   # [(từ, số trang), ...]


def build_sections(pages):
    """Gom văn bản thành các mục, mỗi mục bắt đầu bằng một dòng 'Điều N'."""
    sections = []
    chapter = ""
    current = Section(title="Phần mở đầu", chapter="")
    for p in pages:
        for line in p["text"].splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if CHAPTER_RE.match(stripped):
                chapter = stripped[:100]
            if HEADING_RE.match(stripped):
                if current.words:
                    sections.append(current)
                current = Section(title=stripped[:120], chapter=chapter)
            current.words.extend((w, p["page"]) for w in stripped.split())
    if current.words:
        sections.append(current)
    return sections


def split_section(section, max_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    """Cắt một mục dài thành nhiều chunk chồng lấn; mỗi chunk giữ tên Điều."""
    words = section.words
    step = max(1, max_words - overlap)
    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + max_words]
        body = " ".join(w for w, _ in window)
        # Chunk tiếp theo của cùng một Điều: thêm tên Điều làm ngữ cảnh
        text = body if start == 0 else f"{section.title} (tiếp): {body}"
        pages_in_chunk = sorted({pg for _, pg in window})
        chunks.append({
            "text": text,
            "page": pages_in_chunk[0],
            "page_end": pages_in_chunk[-1],
            "section": section.title,
            "chapter": section.chapter,
        })
        if start + max_words >= len(words):
            break
    return chunks


def make_chunks(pages, max_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    chunks = []
    for sec in build_sections(pages):
        chunks.extend(split_section(sec, max_words, overlap))
    return chunks


# ============================================================
# 3. EMBEDDING + CHROMADB
# ============================================================
_embed_model = None
_chroma_client = None


def get_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def get_chroma():
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    return _chroma_client


def embed(texts):
    """Vector đã chuẩn hoá về độ dài 1 -> cosine = tích vô hướng."""
    return get_embed_model().encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    ).tolist()


def count_too_long(chunks):
    """Đếm chunk vượt giới hạn token của mô hình (MiniLM: 128 token)."""
    model = get_embed_model()
    limit = model.max_seq_length
    tok = model.tokenizer
    n = sum(1 for c in chunks if len(tok.encode(c["text"])) > limit)
    return n, limit


def build_index(pdf_path, max_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP,
                name=COLLECTION_NAME, batch_size=256):
    """Lập chỉ mục lại từ đầu cho một file PDF. Trả về thống kê."""
    pages = extract_pages(pdf_path)
    if is_scanned(pages):
        raise ValueError("PDF có vẻ là ảnh scan (không trích được chữ). "
                         "Cần OCR trước khi lập chỉ mục.")
    pages = remove_repeated_lines(pages)
    chunks = make_chunks(pages, max_words, overlap)
    if not chunks:
        raise ValueError("Không tạo được đoạn văn bản nào từ file PDF.")

    client = get_chroma()
    try:
        client.delete_collection(name)       # xoá chỉ mục cũ (thay nóng chỉ mục)
    except Exception:
        pass
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        col.add(
            ids=[f"chunk_{i + j}" for j in range(len(batch))],
            documents=[c["text"] for c in batch],
            embeddings=embed([c["text"] for c in batch]),
            metadatas=[{k: c[k] for k in ("page", "page_end", "section", "chapter")}
                       for c in batch],
        )

    too_long, limit = count_too_long(chunks)
    n_sections = len({c["section"] for c in chunks})
    return {
        "pages": len(pages),
        "sections": n_sections,
        "chunks": len(chunks),
        "too_long": too_long,
        "token_limit": limit,
    }


def index_size(name=COLLECTION_NAME):
    try:
        return get_chroma().get_collection(name).count()
    except Exception:
        return 0


# ============================================================
# 4. TRUY XUẤT
# ============================================================
def retrieve(question, k=TOP_K, name=COLLECTION_NAME):
    col = get_chroma().get_collection(name)
    res = col.query(query_embeddings=embed([question]),
                    n_results=min(k, col.count()))
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0],
                               res["distances"][0]):
        hits.append({
            "text": doc,
            "page": meta.get("page"),
            "page_end": meta.get("page_end"),
            "section": meta.get("section", ""),
            "score": round(1 - dist, 4),     # khoảng cách cosine -> độ tương đồng
        })
    return hits


def page_label(hit):
    p, pe = hit["page"], hit.get("page_end")
    return f"trang {p}" if not pe or pe == p else f"trang {p}-{pe}"


# ============================================================
# 5. GỌI LLM (Gemini / OpenAI / Ollama)
# ============================================================
SYSTEM_PROMPT = (
    "Bạn là trợ lý tra cứu Sổ tay sinh viên. "
    "Trả lời ngắn gọn, chính xác bằng tiếng Việt."
)

RAG_PROMPT = """Quy tắc bắt buộc:
1. Chỉ dùng thông tin trong các đoạn trích bên dưới, không dùng kiến thức bên ngoài.
2. Nếu các đoạn trích không có thông tin để trả lời, chỉ trả lời đúng câu: "{not_found}"
3. Giữ nguyên các con số, mốc thời gian, điều kiện như trong đoạn trích.
4. Ghi nguồn sau mỗi ý theo dạng (Điều ..., trang X) dựa trên nhãn của đoạn trích.

Các đoạn trích từ Sổ tay sinh viên:
{context}

Câu hỏi: {question}
Trả lời:"""


def call_llm(prompt, provider="gemini", model=None, temperature=0.1):
    provider = provider.lower()
    model = model or DEFAULT_MODELS[provider]

    if provider == "gemini":
        from google import genai
        from google.genai import types
        # đọc GEMINI_API_KEY (hoặc GOOGLE_API_KEY); timeout tính bằng mili giây
        client = genai.Client(http_options=types.HttpOptions(timeout=LLM_TIMEOUT * 1000))
        resp = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT, temperature=temperature),
        )
        return (resp.text or "").strip()

    if provider == "openai":
        from openai import OpenAI
        client = OpenAI(timeout=LLM_TIMEOUT, max_retries=1)  # đọc OPENAI_API_KEY
        resp = client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content.strip()

    if provider == "ollama":
        import requests
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "stream": False,
                "options": {"temperature": temperature},
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": prompt}],
            },
            timeout=max(LLM_TIMEOUT, 300),  # mô hình cục bộ chạy chậm hơn
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()

    raise ValueError(f"Provider không hỗ trợ: {provider}")


# ============================================================
# 6. HỎI ĐÁP
# ============================================================
def build_context(hits):
    blocks = []
    for i, h in enumerate(hits, start=1):
        blocks.append(f"[Đoạn {i} | {h['section']} | {page_label(h)}]\n{h['text']}")
    return "\n\n".join(blocks)


def answer_with_rag(question, k=TOP_K, min_score=MIN_SCORE,
                    provider="gemini", model=None):
    """Trả về (câu trả lời, danh sách đoạn truy xuất, có gọi LLM hay không)."""
    t0 = time.time()
    hits = retrieve(question, k)
    relevant = [h for h in hits if h["score"] >= min_score]
    top = hits[0]["score"] if hits else 0
    print(f"[RAG] truy xuất {len(hits)} đoạn, {len(relevant)} đạt ngưỡng, "
          f"điểm cao nhất {top:.2f} ({time.time() - t0:.2f}s)", flush=True)
    if not relevant:
        # Không đoạn nào đủ liên quan -> không gọi LLM, tránh bịa
        return NOT_FOUND_MSG, hits, False
    prompt = RAG_PROMPT.format(not_found=NOT_FOUND_MSG,
                               context=build_context(relevant),
                               question=question)
    t1 = time.time()
    print(f"[RAG] đang gọi {provider} / {model or DEFAULT_MODELS[provider]} ...", flush=True)
    answer = call_llm(prompt, provider, model)
    print(f"[RAG] LLM trả lời sau {time.time() - t1:.2f}s", flush=True)
    return answer, hits, True


def answer_without_rag(question, provider="gemini", model=None):
    return call_llm(question, provider, model)