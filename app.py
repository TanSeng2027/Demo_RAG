"""
app.py - Giao diện Streamlit, gọi backend FastAPI (api.py) qua HTTP.

Chạy backend trước:  uvicorn api:app --port 8000
Rồi chạy giao diện:  streamlit run app.py
"""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
MODES = {"Có RAG": "rag", "Không RAG": "no_rag", "So sánh cả hai": "compare"}

st.set_page_config(page_title="Tra cứu Sổ tay sinh viên", layout="wide")


# ------------------------------------------------------------
# GỌI API
# ------------------------------------------------------------
def api(method, path, timeout=30, **kwargs):
    """Gọi API; trả về (dữ liệu, thông báo lỗi)."""
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
    except requests.ConnectionError:
        return None, (f"Không kết nối được backend tại {API_URL}. "
                      "Hãy chạy: uvicorn api:app --port 8000")
    except requests.Timeout:
        return None, "Backend phản hồi quá lâu."
    if r.ok:
        return r.json(), None
    try:
        detail = r.json().get("detail", r.text)
    except ValueError:
        detail = r.text
    if isinstance(detail, list):  # lỗi kiểm tra dữ liệu của FastAPI
        detail = "; ".join(d.get("msg", str(d)) for d in detail)
    return None, f"Lỗi {r.status_code}: {detail}"


@st.cache_data(ttl=60, show_spinner=False)
def get_config():
    return api("GET", "/config")


cfg, err = get_config()
if err:
    st.error(err)
    st.stop()


# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
with st.sidebar:
    st.header("1. Tài liệu")
    uploaded = st.file_uploader("Tải file PDF Sổ tay sinh viên", type="pdf")
    col_a, col_b = st.columns(2)
    chunk_words = col_a.number_input("Từ / chunk", 20, 400, cfg["chunk_words"], 5)
    overlap = col_b.number_input("Chồng lấn", 0, 200, cfg["chunk_overlap"], 5)

    if st.button("Lập chỉ mục", type="primary", disabled=uploaded is None,
                 use_container_width=True):
        with st.spinner("Đang đọc PDF, chia đoạn và tạo embedding..."):
            stats, err = api(
                "POST", "/index", timeout=1800,
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                data={"chunk_words": int(chunk_words), "chunk_overlap": int(overlap)},
            )
        if err:
            st.error(err)
        else:
            st.session_state.messages = []
            st.success(f"Xong trong {stats['elapsed']}s")

    status, err = api("GET", "/index/status")
    if err:
        st.error(err)
    elif status["ready"]:
        st.caption(f"Chỉ mục hiện có **{status['chunks']}** đoạn.")
        if status.get("outdated"):
            st.warning("Chỉ mục được tạo bằng phiên bản cũ của bộ chia đoạn. "
                       "Hãy tải PDF và bấm **Lập chỉ mục** lại.")
        s = status["last_stats"]
        if s:
            st.caption(f"{s['pages']} trang · {s['sections']} mục · {s['chunks']} đoạn")
            if s["too_long"]:
                st.warning(f"{s['too_long']} đoạn vượt {s['token_limit']} token "
                           "của mô hình embedding, phần cuối bị cắt khi mã hoá. "
                           "Hãy giảm số từ / chunk.")
    elif status["indexing"]:
        st.info("Backend đang lập chỉ mục...")
    else:
        st.info("Chưa có chỉ mục. Hãy tải PDF và bấm **Lập chỉ mục**.")

    st.header("2. Mô hình ngôn ngữ")
    st.caption(f"**{cfg['llm_model']}** chạy cục bộ qua Ollama")

    st.header("3. Truy xuất")
    top_k = st.slider("Số đoạn truy xuất (K)", 1, 15, cfg["top_k"])
    min_score = st.slider("Ngưỡng tương đồng tối thiểu", 0.0, 1.0,
                          float(cfg["min_score"]), 0.05)

    st.header("4. Chế độ")
    mode_label = st.radio("Trả lời", list(MODES))
    if st.button("Xoá lịch sử hỏi đáp", use_container_width=True):
        st.session_state.messages = []

    st.caption(f"Backend: {API_URL}")


# ------------------------------------------------------------
# KHU VỰC CHÍNH
# ------------------------------------------------------------
st.title("Trợ lý tra cứu Sổ tay sinh viên")
st.caption("Retrieval-Augmented Generation: tìm đúng đoạn trong sổ tay, "
           "rồi để mô hình ngôn ngữ trả lời kèm số trang.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(hits):
    with st.expander(f"Xem {len(hits)} đoạn trích nguồn"):
        for i, h in enumerate(hits, start=1):
            if h.get("expanded"):
                how = "*bổ sung cùng mục*"
            else:
                how = f"tương đồng `{h['score']:.2f}`"
                if not h.get("used"):
                    how += " · *dưới ngưỡng, không dùng*"
            where = f"{h['doc']} › " if h.get("doc") and h["doc"] != h["section"] else ""
            st.markdown(f"**{i}. {where}{h['section']}** · {h['page_label']} · {how}")
            st.caption(h["text"])


def render_answer(msg):
    r = msg["resp"]
    if r["mode"] == "compare":
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### Không RAG")
            st.markdown(r["no_rag_answer"])
        with c2:
            st.markdown("##### Có RAG")
            st.markdown(r["rag_answer"])
            show_sources(r["hits"])
    elif r["mode"] == "rag":
        st.markdown(r["rag_answer"])
        show_sources(r["hits"])
    else:
        st.markdown(r["no_rag_answer"])
    st.caption(f"{r['provider']} · {r['model']} · {r['elapsed']:.1f}s")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_answer(msg)

question = st.chat_input("Ví dụ: Điểm trung bình bao nhiêu thì bị cảnh báo học vụ?")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Đang tìm trong sổ tay và soạn câu trả lời..."):
            # compare = 2 lần gọi LLM, mỗi lần tối đa LLM_TIMEOUT (300s) ở backend
            resp, err = api("POST", "/ask", timeout=660, json={
                "question": question, "mode": MODES[mode_label],
                "top_k": top_k, "min_score": min_score,
            })
        if err:
            st.error(err)
            st.stop()
        msg = {"role": "assistant", "resp": resp}
        render_answer(msg)
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(msg)
