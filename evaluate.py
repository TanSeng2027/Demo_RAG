"""
evaluate.py - Chạy bộ câu hỏi thử nghiệm để lấy số liệu cho Chương 5.

Cách dùng:
    python evaluate.py --pdf data/so_tay.pdf --questions questions.csv
    python evaluate.py --questions questions.csv --no-llm    # chỉ đo Hit@K, không gọi LLM

LLM cố định là Qwen 2.5 3B qua Ollama (cần chạy Ollama trước, trừ khi dùng --no-llm).
Hit@K chỉ tính trên top-K của tìm kiếm vector, không tính các đoạn mở rộng cùng mục.

File questions.csv (UTF-8) gồm các cột:
    question        câu hỏi
    expected_answer đáp án chuẩn (nhóm tự tra trong sổ tay)
    expected_page   trang chứa đáp án; để trống với câu ngoài phạm vi
    type            truc_tiep | dien_dat_khac | ngoai_pham_vi

Kết quả ghi ra results.csv. Cột rag_correct / no_rag_correct để nhóm tự chấm
(1 = đúng, 0 = sai), sau đó tính độ chính xác.
"""

import argparse
import csv
import time

import rag_core as rc


def page_hit(hits, expected_page):
    """Có đoạn nào trong top-K phủ trang đáp án không."""
    for h in hits:
        start = h["page"]
        end = h.get("page_end") or start
        if start <= expected_page <= end:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", help="Lập chỉ mục lại từ file PDF này trước khi đánh giá")
    ap.add_argument("--questions", default="questions.csv")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--k", type=int, default=rc.TOP_K)
    ap.add_argument("--min-score", type=float, default=rc.MIN_SCORE)
    ap.add_argument("--no-llm", action="store_true", help="Chỉ đánh giá bộ truy xuất")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="Nghỉ giữa các câu (giây) cho máy đỡ nóng khi chạy LLM cục bộ")
    args = ap.parse_args()

    if args.pdf:
        print("Đang lập chỉ mục:", rc.build_index(args.pdf))
    if rc.index_size() == 0:
        raise SystemExit("Chưa có chỉ mục. Chạy lại với --pdf data/so_tay.pdf")
    if not rc.index_is_current():
        raise SystemExit("Chỉ mục được tạo bằng phiên bản cũ. Chạy lại với --pdf data/so_tay.pdf")

    with open(args.questions, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    results = []
    hit_total = hit_count = 0
    oos_total = oos_refused = oos_refused_norag = 0
    rag_times, norag_times = [], []

    for i, row in enumerate(rows, start=1):
        q = row["question"].strip()
        qtype = row.get("type", "").strip()
        exp_page = row.get("expected_page", "").strip()
        print(f"[{i}/{len(rows)}] {q}")

        out = {**row, "retrieved_pages": "", "top1_score": "", "hit": "",
               "rag_answer": "", "no_rag_answer": "",
               "rag_time": "", "no_rag_time": "",
               "rag_correct": "", "no_rag_correct": ""}

        if args.no_llm:
            hits = rc.retrieve(q, args.k)
        else:
            try:
                t0 = time.time()
                out["rag_answer"], hits, _ = rc.answer_with_rag(q, args.k, args.min_score)
                rag_times.append(time.time() - t0)
                out["rag_time"] = f"{rag_times[-1]:.2f}"

                t0 = time.time()
                out["no_rag_answer"] = rc.answer_without_rag(q)
                norag_times.append(time.time() - t0)
                out["no_rag_time"] = f"{norag_times[-1]:.2f}"
            except rc.LLMError as e:
                raise SystemExit(f"Lỗi LLM: {e}")

        # Hit@K chỉ tính trên top-K thật, bỏ các đoạn mở rộng cùng mục
        hits = [h for h in hits if not h.get("expanded")]
        out["retrieved_pages"] = "; ".join(rc.page_label(h) for h in hits)
        out["top1_score"] = f"{hits[0]['score']:.3f}" if hits else ""

        if exp_page.isdigit():
            hit_total += 1
            ok = page_hit(hits, int(exp_page))
            hit_count += ok
            out["hit"] = int(ok)

        if qtype == "ngoai_pham_vi" and not args.no_llm:
            oos_total += 1
            oos_refused += rc.NOT_FOUND_MSG.lower() in out["rag_answer"].lower()
            # Với "Không RAG" chỉ coi là từ chối nếu mô hình tự nói không biết
            ans = out["no_rag_answer"].lower()
            oos_refused_norag += any(s in ans for s in ("không có thông tin", "không biết",
                                                        "không rõ", "không đề cập"))
        results.append(out)
        if args.sleep:
            time.sleep(args.sleep)

    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\n========== TỔNG HỢP ==========")
    if hit_total:
        print(f"Hit@{args.k} của bộ truy xuất: {hit_count}/{hit_total} "
              f"= {100 * hit_count / hit_total:.1f}%")
    if oos_total:
        print(f"Từ chối đúng câu ngoài phạm vi - Có RAG:   {oos_refused}/{oos_total}")
        print(f"Từ chối đúng câu ngoài phạm vi - Không RAG: {oos_refused_norag}/{oos_total}"
              " (ước lượng theo từ khoá, nên kiểm tra lại bằng mắt)")
    if rag_times:
        print(f"Thời gian trung bình - Có RAG: {sum(rag_times) / len(rag_times):.2f}s, "
              f"Không RAG: {sum(norag_times) / len(norag_times):.2f}s")
    print(f"Đã ghi chi tiết vào {args.out}. Mở bằng Excel và chấm cột "
          "rag_correct / no_rag_correct để tính độ chính xác.")


if __name__ == "__main__":
    main()
