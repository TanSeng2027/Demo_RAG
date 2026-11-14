"""
api.py - Backend FastAPI cho trợ lý tra cứu Sổ tay sinh viên.

Chạy:   uvicorn api:app --reload --port 8000
Tài liệu API tự sinh: http://localhost:8000/docs
"""

import os
import shutil
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import rag_core as rc

DATA_DIR = os.getenv("DATA_DIR", "data")
PDF_PATH = os.path.join(DATA_DIR, "so_tay.pdf")
os.makedirs(DATA_DIR, exist_ok=True)

# Chỉ cho một lần lập chỉ mục chạy tại một thời điểm
_index_lock = threading.Lock()
_last_stats: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tải mô hình embedding một lần khi khởi động server
    rc.get_embed_model()
    yield


app = FastAPI(
    title="API tra cứu Sổ tay sinh viên (RAG)",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# SCHEMA
# ============================================================
class Hit(BaseModel):
    text: str
    page: Optional[int] = None
    page_end: Optional[int] = None
    section: str = ""
    score: float
    page_label: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    mode: Literal["rag", "no_rag", "compare"] = "rag"
    top_k: int = Field(rc.TOP_K, ge=1, le=20)
    min_score: float = Field(rc.MIN_SCORE, ge=0.0, le=1.0)
    provider: Literal["gemini", "openai", "ollama"] = "gemini"
    model: Optional[str] = None


class AskResponse(BaseModel):
    question: str
    mode: str
    rag_answer: Optional[str] = None
    no_rag_answer: Optional[str] = None
    hits: list[Hit] = []
    llm_called: bool = False
    provider: str
    model: str
    elapsed: float


class IndexResponse(BaseModel):
    pages: int
    sections: int
    chunks: int
    too_long: int
    token_limit: int
    elapsed: float


class StatusResponse(BaseModel):
    ready: bool
    chunks: int
    indexing: bool
    last_stats: dict


# ============================================================
# ENDPOINTS
# ============================================================
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/config")
def config():
    """Giá trị mặc định để giao diện hiển thị."""
    return {
        "chunk_words": rc.CHUNK_WORDS,
        "chunk_overlap": rc.CHUNK_OVERLAP,
        "top_k": rc.TOP_K,
        "min_score": rc.MIN_SCORE,
        "default_models": rc.DEFAULT_MODELS,
        "embed_model": rc.EMBED_MODEL_NAME,
    }


@app.get("/index/status", response_model=StatusResponse)
def index_status():
    n = rc.index_size()
    return StatusResponse(ready=n > 0, chunks=n,
                          indexing=_index_lock.locked(), last_stats=_last_stats)


@app.post("/index", response_model=IndexResponse)
def build_index(
    file: UploadFile = File(..., description="File PDF Sổ tay sinh viên"),
    chunk_words: int = Form(rc.CHUNK_WORDS, ge=20, le=400),
    chunk_overlap: int = Form(rc.CHUNK_OVERLAP, ge=0, le=200),
):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Chỉ nhận file PDF.")
    if chunk_overlap >= chunk_words:
        raise HTTPException(400, "Chồng lấn phải nhỏ hơn số từ / chunk.")
    if not _index_lock.acquire(blocking=False):
        raise HTTPException(409, "Đang lập chỉ mục, hãy thử lại sau.")
    try:
        tmp_path = PDF_PATH + ".uploading"
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        t0 = time.time()
        try:
            stats = rc.build_index(tmp_path, chunk_words, chunk_overlap)
        except ValueError as e:
            os.remove(tmp_path)
            raise HTTPException(400, str(e))
        os.replace(tmp_path, PDF_PATH)
        stats["elapsed"] = round(time.time() - t0, 1)
        _last_stats.clear()
        _last_stats.update(stats)
        return IndexResponse(**stats)
    finally:
        _index_lock.release()


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if req.mode in ("rag", "compare") and rc.index_size() == 0:
        raise HTTPException(409, "Chưa có chỉ mục. Hãy tải PDF và lập chỉ mục trước.")
    if _index_lock.locked():
        raise HTTPException(409, "Đang lập chỉ mục, hãy thử lại sau.")

    model = req.model or rc.DEFAULT_MODELS[req.provider]
    out = AskResponse(question=req.question, mode=req.mode,
                      provider=req.provider, model=model, elapsed=0.0)
    t0 = time.time()
    try:
        if req.mode in ("rag", "compare"):
            answer, hits, called = rc.answer_with_rag(
                req.question, req.top_k, req.min_score, req.provider, model)
            out.rag_answer = answer
            out.llm_called = called
            out.hits = [Hit(**h, page_label=rc.page_label(h)) for h in hits]
        if req.mode in ("no_rag", "compare"):
            out.no_rag_answer = rc.answer_without_rag(req.question, req.provider, model)
    except Exception as e:  # lỗi khoá API, sai tên model, Ollama chưa chạy, quota...
        raise HTTPException(502, f"Lỗi khi gọi mô hình ngôn ngữ: {e}")
    out.elapsed = round(time.time() - t0, 2)
    return out
