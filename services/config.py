"""
Ngưỡng điểm (cosine similarity, embedding đã chuẩn hoá -> điểm trong khoảng [-1, 1]).

Các giá trị dưới đây là điểm khởi đầu hợp lý cho model AITeamVN/Vietnamese_Embedding (họ bge-m3).
BẮT BUỘC hiệu chỉnh lại bằng: python scripts/calibrate_thresholds.py
(xem điểm của câu đúng chủ đề / lệch chủ đề rồi đặt ngưỡng ở khoảng giữa).
"""

EMBEDDING_MODEL = "AITeamVN/Vietnamese_Embedding"
LLM_MODEL = "llama3.2"  # Ollama model name (không có version suffix ":1.5b" thì Ollama sẽ chọn model nặng hơn, chậm hơn)

# --- Câu hỏi chung (small talk) -------------------------------------------
GENERAL_THRESHOLD = 0.80        # khớp ngữ nghĩa với intent chung
GENERAL_MAX_WORDS = 8           # câu dài hơn -> coi như câu hỏi luật, không xét small talk

# --- FAQ ---------------------------------------------------------------------
FAQ_DIRECT_THRESHOLD = 0.82     # >= : trả lời thẳng từ FAQ, không gọi LLM
FAQ_SUGGEST_THRESHOLD = 0.62    # >= : đủ gần để gợi ý "Có phải bạn muốn hỏi..."
FAQ_MAX_SUGGESTIONS = 3

# --- RAG ---------------------------------------------------------------------
RAG_TOP_K = 3
# Đo bằng calibrate_thresholds.py: câu luật hợp lệ đạt 0.33-0.68, câu lệch chủ đề <= 0.20
# (chunk dài ~380 từ nên điểm cosine thấp hơn FAQ nhiều).
RAG_HIGH_THRESHOLD = 0.50       # >= : ngữ cảnh tốt, gọi LLM bình thường
RAG_LOW_THRESHOLD = 0.27        # <  : KHÔNG gọi LLM, chuyển hướng (fallback)
                                # ở giữa: gọi LLM nhưng kèm cảnh báo + gợi ý

# Câu LLM dùng khi không tìm thấy quy định (phải khớp SYSTEM_PROMPT trong app.py)
LLM_NOT_FOUND_MARKER = "không quy định cụ thể"
