"""
Router ý định: khớp câu hỏi người dùng với
  (1) bộ câu hỏi chung  - data/general_intents.json
  (2) bộ FAQ            - data/faq.json
Dùng chung model embedding với RAGEngine để không phải load model 2 lần.
"""
import json
import random
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from services import config
from services.text_utils import strip_accents, lower_clean, word_count


@dataclass
class GeneralMatch:
    intent_id: str
    response: str
    score: float
    method: str  # keyword | embedding


@dataclass
class FaqHit:
    item: dict
    score: float
    matched_question: str

    @property
    def id(self):
        return self.item["id"]


@dataclass
class _Bank:
    texts: List[str] = field(default_factory=list)
    owners: List[int] = field(default_factory=list)   # index của intent/FAQ sở hữu câu mẫu
    vectors: Optional[np.ndarray] = None


def _norm_key(text: str) -> str:
    t = strip_accents(lower_clean(text))
    return "".join(c for c in t if c.isalnum() or c == " ").strip()


class IntentRouter:
    def __init__(self, model, faq_path="data/faq.json", general_path="data/general_intents.json"):
        self.model = model

        with open(faq_path, encoding="utf-8") as f:
            self.faq_items = json.load(f)["items"]
        with open(general_path, encoding="utf-8") as f:
            self.intents = json.load(f)["intents"]

        self.faq_by_id = {it["id"]: it for it in self.faq_items}

        # Từ khoá small talk (không dấu) -> intent
        self.keyword_map = {}
        for idx, intent in enumerate(self.intents):
            for kw in intent.get("keywords", []):
                self.keyword_map[_norm_key(kw)] = idx

        self.faq_bank = self._build_bank(
            [(i, q) for i, it in enumerate(self.faq_items) for q in it["questions"]])
        self.general_bank = self._build_bank(
            [(i, ex) for i, it in enumerate(self.intents) for ex in it.get("examples", [])])

    def _encode(self, texts):
        vecs = self.model.encode(texts, normalize_embeddings=True)
        return np.asarray(vecs, dtype="float32")

    def _build_bank(self, pairs) -> _Bank:
        bank = _Bank(owners=[p[0] for p in pairs], texts=[p[1] for p in pairs])
        if bank.texts:
            bank.vectors = self._encode(bank.texts)
        return bank

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text])[0]

    # ------------------------------------------------------------- general
    def match_general(self, text: str, q_vec: Optional[np.ndarray] = None) -> Optional[GeneralMatch]:
        key = _norm_key(text)

        # 1) Khớp từ khoá: cả câu đúng bằng từ khoá ("chào", "cảm ơn bạn")
        #    hoặc câu rất ngắn bắt đầu bằng từ khoá ("cảm ơn nhé bot")
        idx = self.keyword_map.get(key)
        if idx is None and word_count(key) <= 4:
            for kw, i in self.keyword_map.items():
                if word_count(kw) >= 2 and key.startswith(kw):
                    idx = i
                    break
        if idx is not None:
            intent = self.intents[idx]
            return GeneralMatch(intent["id"], random.choice(intent["responses"]), 1.0, "keyword")

        # 2) Khớp ngữ nghĩa - chỉ với câu ngắn để không "nuốt" câu hỏi luật
        if word_count(text) > config.GENERAL_MAX_WORDS or self.general_bank.vectors is None:
            return None
        q_vec = self.embed_query(text) if q_vec is None else q_vec
        sims = self.general_bank.vectors @ q_vec
        best = int(np.argmax(sims))
        score = float(sims[best])
        if score >= config.GENERAL_THRESHOLD:
            intent = self.intents[self.general_bank.owners[best]]
            return GeneralMatch(intent["id"], random.choice(intent["responses"]), score, "embedding")
        return None

    # ------------------------------------------------------------- FAQ
    def match_faq(self, text: str, top_n: int = 5, q_vec: Optional[np.ndarray] = None) -> List[FaqHit]:
        """Trả về top_n FAQ (mỗi FAQ lấy câu mẫu có điểm cao nhất), sắp xếp giảm dần."""
        if self.faq_bank.vectors is None:
            return []
        q_vec = self.embed_query(text) if q_vec is None else q_vec
        sims = self.faq_bank.vectors @ q_vec

        best_per_item = {}
        for j, s in enumerate(sims):
            owner = self.faq_bank.owners[j]
            if owner not in best_per_item or s > best_per_item[owner][0]:
                best_per_item[owner] = (float(s), self.faq_bank.texts[j])

        hits = [FaqHit(self.faq_items[o], s, q) for o, (s, q) in best_per_item.items()]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_n]
