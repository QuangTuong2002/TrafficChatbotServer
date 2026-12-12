"""
Hiệu chỉnh ngưỡng điểm cho FAQ / RAG.
Chạy:  python scripts/calibrate_thresholds.py

In ra điểm cao nhất của từng câu thử với FAQ và RAG. Cách đặt ngưỡng:
  - FAQ_DIRECT_THRESHOLD : thấp hơn một chút so với điểm thấp nhất của nhóm "paraphrase FAQ".
  - RAG_LOW_THRESHOLD    : cao hơn điểm cao nhất của nhóm "lệch chủ đề".
  - RAG_HIGH_THRESHOLD   : khoảng điểm trung bình của nhóm "câu hỏi luật khác (không có trong FAQ)".
Thêm câu thật từ người dùng vào các nhóm dưới đây để kết quả sát thực tế hơn.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services import config  # noqa: E402
from services.rag_engine import RAGEngine  # noqa: E402
from services.intent_router import IntentRouter  # noqa: E402

GROUPS = {
    "paraphrase FAQ": [
        "vượt đèn đỏ bằng xe máy thì bị phạt nhiêu tiền",
        "uống 2 lon bia rồi chạy xe máy bị phạt sao",
        "ko đội nón bảo hiểm phạt bao nhiêu",
        "lái ô tô mà nghe điện thoại có sao không",
    ],
    "câu hỏi luật khác (không có trong FAQ)": [
        "xe máy chạy quá tốc độ 15km/h phạt bao nhiêu",
        "đỗ ô tô trên vỉa hè bị phạt thế nào",
        "không nhường đường cho xe cứu thương",
        "lạng lách đánh võng bị xử lý ra sao",
    ],
    "lệch chủ đề": [
        "hôm nay ăn gì",
        "cách nấu bún bò Huế",
        "giá bitcoin hôm nay",
        "thủ tục ly hôn như thế nào",
    ],
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252) không in được tiếng Việt
    rag =RAGEngine(model_name=config.EMBEDDING_MODEL)
    router = IntentRouter(rag.model)
    print(f"{'nhóm':<40} {'faq':>6} {'rag':>6}  câu")
    for group, qs in GROUPS.items():
        for q in qs:
            vec = router.embed_query(q)
            faq = router.match_faq(q, q_vec=vec)
            rag_hits = rag.search(q, k=1, q_vec=vec[None, :])
            fs = faq[0].score if faq else 0.0
            rs = rag_hits[0]["score"] if rag_hits else 0.0
            print(f"{group:<40} {fs:6.3f} {rs:6.3f}  {q}")
    print(f"\nNgưỡng hiện tại: FAQ_DIRECT={config.FAQ_DIRECT_THRESHOLD} "
          f"FAQ_SUGGEST={config.FAQ_SUGGEST_THRESHOLD} "
          f"RAG_HIGH={config.RAG_HIGH_THRESHOLD} RAG_LOW={config.RAG_LOW_THRESHOLD}")


if __name__ == "__main__":
    main()
