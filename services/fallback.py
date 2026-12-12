"""
Cơ chế fallback theo điểm tin cậy - quyết định MỖI câu hỏi được xử lý theo nhánh nào,
để khi điểm thấp bot chuyển hướng mượt thay vì để LLM bịa câu trả lời.

Các nhánh (tier):
  faq_direct   : FAQ khớp rất cao -> trả lời ngay từ dữ liệu đã kiểm duyệt (không gọi LLM)
  clarify      : khớp nhóm lỗi nhưng thiếu loại phương tiện -> hỏi lại kèm nút chọn
  rag_confident: ngữ cảnh RAG tốt -> gọi LLM bình thường
  rag_uncertain: ngữ cảnh RAG trung bình -> gọi LLM + ghi chú độ tin cậy + gợi ý câu liên quan
  suggest      : RAG yếu nhưng có FAQ gần giống -> "Có phải bạn muốn hỏi...?" (không gọi LLM)
  redirect     : không có gì đủ gần -> hướng dẫn cách hỏi + câu ví dụ (không gọi LLM)
"""
import re
from dataclasses import dataclass, field
from typing import List, Optional

from services import config
from services.intent_router import FaqHit
from services.text_utils import strip_accents, lower_clean

VEHICLE_PATTERNS = {
    "xe_may": r"\b(xe may|xe gan may|mo to|moto|xe tay ga|xe so|xe om|xe 2 banh|xe hai banh|xe dien)\b",
    "o_to": r"\b(o to|oto|xe hoi|xe con|xe tai|xe khach|xe 4 banh|xe bon banh|tai xe|xe ban tai)\b",
    "xe_dap": r"\b(xe dap|xe dap dien|xe dap may|xe tho so|xich lo)\b",
}
VEHICLE_LABELS = {"xe_may": "Xe máy", "o_to": "Ô tô", "xe_dap": "Xe đạp / xe đạp điện"}

EXAMPLE_QUESTIONS = [
    "Xe máy vượt đèn đỏ phạt bao nhiêu?",
    "Ô tô vi phạm nồng độ cồn bị phạt thế nào?",
    "Không đội mũ bảo hiểm bị phạt bao nhiêu?",
]


@dataclass
class Decision:
    tier: str
    message: Optional[str] = None             # câu trả lời dựng sẵn (khi không gọi LLM)
    call_llm: bool = False
    note: Optional[str] = None                # ghi chú kèm sau câu trả lời LLM
    suggestions: List[str] = field(default_factory=list)  # câu hỏi gợi ý -> nút bấm
    debug: dict = field(default_factory=dict)


def detect_vehicle(text: str) -> Optional[str]:
    t = strip_accents(lower_clean(text))
    for v, pat in VEHICLE_PATTERNS.items():
        if re.search(pat, t):
            return v
    return None


def _suggest_list(faq_hits: List[FaqHit], exclude_ids=()) -> List[str]:
    out = []
    for h in faq_hits:
        if h.score >= config.FAQ_SUGGEST_THRESHOLD and h.id not in exclude_ids:
            out.append(h.item["questions"][0])
        if len(out) >= config.FAQ_MAX_SUGGESTIONS:
            break
    return out


def format_faq_answer(item: dict) -> str:
    return (f"{item['answer']}\n\n"
            f"📌 *Căn cứ: {item['can_cu']} – Nghị định 168/2024/NĐ-CP.*")


class FallbackPolicy:
    def decide_before_rag(self, query: str, faq_hits: List[FaqHit]) -> Optional[Decision]:
        """Gọi TRƯỚC RAG. Trả về Decision nếu FAQ đủ để xử lý, ngược lại None -> chạy RAG."""
        if not faq_hits or faq_hits[0].score < config.FAQ_DIRECT_THRESHOLD:
            return None

        top = faq_hits[0]
        dbg = {"faq_top": top.id, "faq_score": round(top.score, 3)}
        user_vehicle = detect_vehicle(query)

        # Người dùng không nêu phương tiện, mà cùng nhóm lỗi có nhiều phương tiện -> hỏi lại
        if user_vehicle is None and top.item.get("vehicle") not in (None, "tat_ca"):
            same_cat = [h for h in faq_hits
                        if h.item["category"] == top.item["category"]
                        and h.score >= config.FAQ_SUGGEST_THRESHOLD]
            vehicles = {h.item["vehicle"] for h in same_cat}
            if len(vehicles) > 1:
                return Decision(
                    tier="clarify",
                    message="Mức phạt khác nhau tùy loại phương tiện. Bạn đang hỏi cho **loại xe nào**?",
                    suggestions=[h.item["questions"][0] for h in same_cat][:config.FAQ_MAX_SUGGESTIONS],
                    debug=dbg,
                )

        # Người dùng nêu phương tiện nhưng FAQ khớp lại là phương tiện khác -> không trả lời thẳng
        faq_vehicle = top.item.get("vehicle")
        if user_vehicle and faq_vehicle not in (None, "tat_ca") and faq_vehicle != user_vehicle:
            return None  # để RAG xử lý

        related = [self_q for self_q in
                   (self._question_of(r, faq_hits) for r in top.item.get("related", [])) if self_q]
        return Decision(
            tier="faq_direct",
            message=format_faq_answer(top.item),
            suggestions=related[:config.FAQ_MAX_SUGGESTIONS],
            debug=dbg,
        )

    @staticmethod
    def _question_of(faq_id, faq_hits):
        for h in faq_hits:
            if h.id == faq_id:
                return h.item["questions"][0]
        return None

    def decide_after_rag(self, query: str, faq_hits: List[FaqHit], rag_hits: List[dict]) -> Decision:
        best = max((h["score"] for h in rag_hits), default=0.0)
        dbg = {"rag_best": round(best, 3),
               "faq_top": faq_hits[0].id if faq_hits else None,
               "faq_score": round(faq_hits[0].score, 3) if faq_hits else None}

        if best >= config.RAG_HIGH_THRESHOLD:
            return Decision(tier="rag_confident", call_llm=True,
                            suggestions=_suggest_list(faq_hits), debug=dbg)

        if best >= config.RAG_LOW_THRESHOLD:
            note = ("ℹ️ *Mình chưa tìm thấy điều khoản khớp hoàn toàn với câu hỏi. "
                    "Bạn nên đối chiếu trích dẫn ở trên với văn bản gốc, hoặc hỏi cụ thể hơn "
                    "(loại phương tiện + hành vi).*")
            if detect_vehicle(query) is None:
                note += "\n\n💡 Câu hỏi chưa nêu **loại phương tiện** – mức phạt có thể khác nhau giữa xe máy, ô tô, xe đạp."
            return Decision(tier="rag_uncertain", call_llm=True, note=note,
                            suggestions=_suggest_list(faq_hits), debug=dbg)

        # Điểm thấp: KHÔNG gọi LLM để tránh trả lời bịa
        sugg = _suggest_list(faq_hits)
        if sugg:
            return Decision(
                tier="suggest",
                message="Mình chưa tìm thấy quy định khớp với câu hỏi của bạn trong Nghị định 168. "
                        "**Có phải bạn muốn hỏi một trong các câu sau?**",
                suggestions=sugg, debug=dbg)

        return Decision(
            tier="redirect",
            message=("Mình chưa tìm thấy nội dung liên quan trong Nghị định 168/2024/NĐ-CP. "
                     "Mình chỉ hỗ trợ câu hỏi về **xử phạt vi phạm giao thông đường bộ** và **trừ điểm GPLX**.\n\n"
                     "Bạn thử hỏi theo mẫu **[loại xe] + [hành vi vi phạm]**, ví dụ:"),
            suggestions=EXAMPLE_QUESTIONS, debug=dbg)

    @staticmethod
    def post_llm(reply: str, decision: Decision, faq_hits: List[FaqHit]) -> Decision:
        """Sau khi LLM trả lời: nếu LLM báo không tìm thấy / lỗi -> bổ sung gợi ý."""
        low = reply.lower()
        if config.LLM_NOT_FOUND_MARKER in low or reply.startswith("⚠️"):
            decision.note = None
            decision.suggestions = _suggest_list(faq_hits) or EXAMPLE_QUESTIONS
            decision.debug["post_llm"] = "not_found_or_error"
        return decision
