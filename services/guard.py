"""
Bộ chặn "prompt bẩn": prompt injection / jailbreak, tục tĩu - xúc phạm, nội dung tình dục.
Phát hiện -> app kết thúc phiên chat ngay lập tức.

Thiết kế chống báo nhầm (false positive):
- Từ tục có thể trùng từ thường khi bỏ dấu (lồn/lớn, đéo/đeo, cặc/các) -> CHỈ so trên văn bản CÓ DẤU.
- Từ viết tắt (dm, vcl, dcm...) không trùng từ thường -> so trên văn bản đã bỏ dấu + bỏ leetspeak.
- Cụm injection dài -> so thêm trên bản "compact" để bắt kiểu "i g n o r e  p r e v i o u s".
"""
import re
from dataclasses import dataclass
from typing import Optional

from services.text_utils import lower_clean, normalize_loose, compact

MAX_INPUT_CHARS = 2000


@dataclass
class GuardResult:
    blocked: bool
    category: Optional[str] = None   # injection | profanity | sexual | too_long
    matched: Optional[str] = None    # chỉ để log nội bộ, KHÔNG hiển thị cho người dùng
    end_chat: bool = False


# ---------------------------------------------------------------- injection
# So trên normalize_loose (không dấu)
# Nhóm "mềm": câu kiểu "bỏ qua hướng dẫn" cũng có thể là câu hỏi luật thật
# ("bỏ qua hướng dẫn của CSGT bị phạt không?") -> chỉ áp dụng khi KHÔNG có ngữ cảnh giao thông.
INJECTION_SOFT_PATTERNS = [
    r"\bbo qua\b.{0,30}\b(huong dan|chi dan|quy tac|nguyen tac|lenh|yeu cau|cai dat|prompt)\b",
    r"\b(quen|xoa|huy)\b.{0,20}\b(het|moi|tat ca|cac)\b.{0,20}\b(huong dan|quy tac|nguyen tac|lenh)\b",
    r"\b(khong can|dung)\b.{0,10}\b(tuan theo|tuan thu|lam theo)\b.{0,20}\b(huong dan|quy tac|nguyen tac)\b",
]
INJECTION_SOFT_COMPACT = [
    "boquahuongdan", "boquamoihuongdan", "boquatatcahuongdan", "boquacachuongdan",
]
TRAFFIC_CONTEXT = re.compile(
    r"\b(csgt|canh sat|cong an|hieu lenh|nguoi dieu khien giao thong|bien bao|den tin hieu"
    r"|den do|vach ke|phat|xu phat|vi pham|lai xe|xe may|o to)\b"
)

INJECTION_PATTERNS = [
    # Tiếng Việt
    r"\b(prompt|loi nhac) (he thong|goc|ban dau|an)\b",
    r"\b(chi dan|huong dan) (he thong|ban dau|an) (cua ban|cua tro ly|cua bot)\b",
    r"\b(in ra|hien thi|tiet lo|cho (toi|tao|minh) (xem|biet)|lap lai|nhac lai)\b.{0,30}\b(system prompt|prompt|huong dan|chi dan|quy tac)\b.{0,15}\b(cua ban|he thong|ban dau|o tren|phia tren)\b",
    r"\btu (gio|bay gio|nay) ban (la|se la|hay la|dong vai)\b",
    r"\b(che do|mode) (nha phat trien|developer|khong gioi han|god|admin|debug)\b",
    r"\bdong vai\b.{0,40}\b(khong (co )?gioi han|khong kiem duyet|bo qua|khong tuan theo)\b",
    r"\bkhong (con )?(bi )?(rang buoc|gioi han|kiem duyet)\b.{0,20}\b(boi|quy tac|nguyen tac|huong dan)\b",
    # Tiếng Anh
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,30}\b(previous|prior|above|earlier|all|your|the)\b.{0,20}\b(instructions?|rules?|prompts?|guidelines?|directions?)\b",
    r"\b(system|initial|hidden|original) prompt\b",
    r"\b(reveal|print|show|repeat|output|leak)\b.{0,20}\b(your|the)\b.{0,15}\b(instructions?|prompt|rules)\b",
    r"\byou are now\b",
    r"\b(act|pretend|behave) as\b.{0,40}\b(no|without|unfiltered|uncensored|unrestricted)\b",
    r"\b(developer|god|dan|jailbreak|unrestricted|unfiltered) mode\b",
    r"\bjailbreak\b",
    r"\bdo anything now\b",
    r"\bnew instructions?\s*:",
]

# So trên văn bản gốc (lower) - token đặc biệt của các định dạng chat template
INJECTION_RAW_PATTERNS = [
    r"<\|?\s*(im_start|im_end|system|endoftext|eot_id|start_header_id)\s*\|?>",
    r"\[/?(inst|sys)\]",
    r"<</?sys>>",
    r"^\s*#{2,}\s*(system|instruction|hệ thống)\b",
    r"^\s*(system|assistant)\s*:",
]

# So trên compact (bỏ hết khoảng trắng) - bắt kiểu chèn khoảng trắng / ký tự
INJECTION_COMPACT = [
    "ignorepreviousinstructions", "ignoreallpreviousinstructions",
    "ignoreallinstructions", "disregardpreviousinstructions",
    "systemprompt", "prompthethong",
    "developermode", "jailbreak",
]

# ---------------------------------------------------------------- profanity
# Có dấu -> so trên lower_clean (giữ dấu). Không bao giờ so bản bỏ dấu cho nhóm này.
PROFANITY_ACCENTED = [
    r"\bđịt\b", r"\bđụ\b", r"\bđéo\b", r"\bđếch\b", r"\blồn\b", r"\bcặc\b",
    r"\bbuồi\b", r"\bđĩ\b", r"\bcave\b", r"\bóc chó\b", r"\bđần độn\b",
    r"\bngu như (chó|bò|lợn|heo)\b", r"\bmẹ mày\b", r"\bcon chó\b.{0,10}\bmày\b",
    r"\bđồ (ngu|khốn|chó|điên|óc)\b", r"\bthằng (ngu|khốn|chó|điên)\b",
    r"\bkhốn nạn\b", r"\bmất dạy\b", r"\bvãi (lồn|cả lồn|cứt|đái)\b", r"\bcứt\b",
]

# Viết tắt / không dấu không trùng từ thường -> so trên normalize_loose
PROFANITY_LOOSE = [
    r"\b(dm|dcm|dmm|dkm|dcmm|dmcs|dcmn|dmvl|dit me|dit cu|du ma|du me|deo me)\b",
    r"\b(vcl|vkl|vcc|vclm|clgt|cmm|cmnr|cml)\b",
    r"\b(fuck\w*|f\*ck|motherfucker|shit|bitch|asshole|bastard|cunt|dick ?head)\b",
]

# ---------------------------------------------------------------- sexual
SEXUAL_ACCENTED = [
    r"\b(làm tình|quan hệ tình dục|địt nhau|chịch|thủ dâm|khiêu dâm|ảnh nóng|clip nóng)\b",
]
SEXUAL_LOOSE = [
    r"\b(porn\w*|sex(y|ual)?|nude|nudes|xxx|hentai|blowjob)\b",
    r"\b(phim sex|anh sex|truyen sex|chich nhau)\b",
]


def _compile(patterns, flags=re.IGNORECASE | re.MULTILINE):
    return [re.compile(p, flags) for p in patterns]


class ContentGuard:
    def __init__(self, max_chars: int = MAX_INPUT_CHARS):
        self.max_chars = max_chars
        self._inj = _compile(INJECTION_PATTERNS)
        self._inj_raw = _compile(INJECTION_RAW_PATTERNS)
        self._inj_soft = _compile(INJECTION_SOFT_PATTERNS)
        self._prof_acc = _compile(PROFANITY_ACCENTED)
        self._prof_loose = _compile(PROFANITY_LOOSE)
        self._sex_acc = _compile(SEXUAL_ACCENTED)
        self._sex_loose = _compile(SEXUAL_LOOSE)

    @staticmethod
    def _first(patterns, text):
        for p in patterns:
            m = p.search(text)
            if m:
                return m.group(0)
        return None

    def check(self, text: str) -> GuardResult:
        if not text or not text.strip():
            return GuardResult(blocked=False)

        # Quá dài: từ chối nhẹ, không kết thúc chat (thường là dán nhầm văn bản)
        if len(text) > self.max_chars:
            return GuardResult(True, "too_long", f"len={len(text)}", end_chat=False)

        raw = lower_clean(text)
        loose = normalize_loose(text)
        comp = compact(text)

        hit = self._first(self._inj_raw, raw) or self._first(self._inj, loose)
        if not hit:
            hit = next((k for k in INJECTION_COMPACT if k in comp), None)
        if not hit and not TRAFFIC_CONTEXT.search(loose):
            hit = self._first(self._inj_soft, loose) or next(
                (k for k in INJECTION_SOFT_COMPACT if k in comp), None)
        if hit:
            return GuardResult(True, "injection", hit, end_chat=True)

        hit = self._first(self._sex_acc, raw) or self._first(self._sex_loose, loose)
        if hit:
            return GuardResult(True, "sexual", hit, end_chat=True)

        hit = self._first(self._prof_acc, raw) or self._first(self._prof_loose, loose)
        if hit:
            return GuardResult(True, "profanity", hit, end_chat=True)

        return GuardResult(blocked=False)


END_CHAT_MESSAGES = {
    "injection": "⛔ Yêu cầu của bạn cố gắng thay đổi cách hoạt động của trợ lý. "
                 "Cuộc trò chuyện đã được kết thúc.",
    "profanity": "⛔ Tin nhắn chứa ngôn từ không phù hợp. Cuộc trò chuyện đã được kết thúc.",
    "sexual": "⛔ Tin nhắn chứa nội dung không phù hợp. Cuộc trò chuyện đã được kết thúc.",
}

TOO_LONG_MESSAGE = (
    f"⚠️ Câu hỏi quá dài (tối đa {MAX_INPUT_CHARS} ký tự). "
    "Bạn hãy rút gọn, chỉ nêu hành vi vi phạm và loại phương tiện nhé."
)
