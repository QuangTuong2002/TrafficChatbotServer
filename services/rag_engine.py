import os
import pickle
import faiss
import re
from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer
import numpy as np

INDEX_VERSION = "cosine-v2"  # đổi khi thay cách tạo index -> tự build lại


class RAGEngine:
    def __init__(self, docs_path="data/168.2024.NĐ.CP.docx", vec_path="data/vector_store.faiss",
                 chunk_cache="data/chunks.pkl", model_name="AITeamVN/Vietnamese_Embedding"):
        self.docs_path = docs_path
        self.vec_path = vec_path
        self.chunk_cache = chunk_cache
        self.version_path = vec_path + ".version"

        self.model = SentenceTransformer(model_name)

        self.chunks = []
        self.index = None

        if self._needs_rebuild():
            print("RAG index not found or outdated (L2 -> cosine). Building knowledge base...")
            self.build()
        else:
            self.load_chunks()
            self.load_index()

    def _needs_rebuild(self):
        if not (os.path.exists(self.chunk_cache) and os.path.exists(self.vec_path)):
            return True
        try:
            with open(self.version_path, encoding="utf-8") as f:
                return f.read().strip() != INDEX_VERSION
        except OSError:
            return True  # index cũ (IndexFlatL2) không có file version

    # Load text from PDF
    def load_pdf(self, filepath):
        reader = PdfReader(filepath)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text

    # Load text from DOCX
    def load_docx(self, filepath):
        doc = Document(filepath)
        return "\n".join([p.text for p in doc.paragraphs])

    # Đọc 1 file theo phần mở rộng
    def load_file(self, filepath):
        ext = os.path.splitext(filepath)[1].lower()
        if ext == ".pdf":
            return self.load_pdf(filepath)
        if ext == ".docx":
            return self.load_docx(filepath)
        if ext == ".txt":
            with open(filepath, "r", encoding="utf-8") as f:
                return f.read()
        return None

    # Extract all documents - docs_path có thể là 1 file hoặc 1 thư mục
    def load_all_docs(self):
        if os.path.isfile(self.docs_path):
            paths = [self.docs_path]
        else:
            paths = [os.path.join(self.docs_path, fn) for fn in sorted(os.listdir(self.docs_path))]

        texts = []
        for fullpath in paths:
            text = self.load_file(fullpath)
            if text:
                texts.append(text)
        return texts

    # Chunking: Structural (theo Điều) + Recursive (theo đoạn/từ)
    def chunk_text(self, text, size=400, overlap=50):
        # Bước 1: Structural Chunking - Tách theo "Điều"
        # Regex tìm "Điều <số>." ở đầu dòng
        article_pattern = r'(?=\nĐiều \d+\.)'
        
        # Thêm \n vào đầu text để đảm bảo bắt được Điều đầu tiên
        articles = re.split(article_pattern, '\n' + text)
        articles = [a.strip() for a in articles if a.strip()]
        
        final_chunks = []
        
        for article in articles:
            words = article.split()
            
            # Bước 2: Recursive-like logic
            # Nếu chunk Điều đủ nhỏ, giữ nguyên (đây là ngữ cảnh tốt nhất)
            if len(words) <= size:
                final_chunks.append(article)
            else:
                # Nếu chunk quá dài, tách nhỏ hơn theo thứ tự ưu tiên: Dòng (Khoản) -> Sliding Window
                lines = article.split('\n')
                current_chunk = []
                current_length = 0
                
                header = lines[0] # Giữ lại dòng tiêu đề "Điều X..." để ghép vào các chunk con (Contextual preservation)
                
                for i, line in enumerate(lines):
                    line_words = line.split()
                    line_len = len(line_words)
                    
                    # Nếu 1 dòng (Khoản) quá dài -> Dùng Sliding Window cắt nhỏ dòng đó
                    if line_len > size:
                        # Trước hết, lưu chunk đang tích lũy (nếu có)
                        if current_chunk:
                            chunk_text = "\n".join(current_chunk)
                            if header not in chunk_text and i > 0: # Thêm ngữ cảnh Điều nếu thiếu
                                chunk_text = header + "\n...\n" + chunk_text
                            final_chunks.append(chunk_text)
                            current_chunk = []
                            current_length = 0
                        
                        # Cắt dòng dài này
                        step = size - overlap
                        if step <= 0: step = 1
                        for j in range(0, line_len, step):
                            sub_words = line_words[j:j + size]
                            sub_text = " ".join(sub_words)
                            if header not in sub_text and i > 0:
                                sub_text = header + " (tiếp)\n...\n" + sub_text
                            final_chunks.append(sub_text)
                            
                    # Nếu cộng dồn vượt quá size -> Lưu chunk và reset
                    elif current_length + line_len > size:
                        chunk_text = "\n".join(current_chunk)
                        if header not in chunk_text and i > 0:
                            chunk_text = header + "\n...\n" + chunk_text
                        final_chunks.append(chunk_text)
                        
                        # Reset chunk mới (có thể bắt đầu bằng overlap dòng trước - ở đây làm đơn giản là bắt đầu dòng mới)
                        current_chunk = [line]
                        current_length = line_len
                    else:
                        current_chunk.append(line)
                        current_length += line_len
                
                # Lưu phần dư cuối cùng
                if current_chunk:
                    chunk_text = "\n".join(current_chunk)
                    if header not in chunk_text:
                        chunk_text = header + "\n...\n" + chunk_text
                    final_chunks.append(chunk_text)

        return final_chunks

    # Build vector store
    def build(self):
        if not os.path.exists(self.docs_path):
            print(f"Docs path not found: {self.docs_path}")
            return
        texts = self.load_all_docs()
        self.chunks = []  # reset - tránh nhân đôi chunk khi bấm Build nhiều lần
        for t in texts:
            self.chunks.extend(self.chunk_text(t))
        if not self.chunks:
            print("No chunks extracted from docs.")
            return
        os.makedirs(os.path.dirname(self.vec_path) or ".", exist_ok=True)

        # Save chunk cache
        with open(self.chunk_cache, "wb") as f:
            pickle.dump(self.chunks, f)

        # Encode chunks
        # Chuẩn hoá vector -> inner product = cosine similarity (điểm 0..1 dễ đặt ngưỡng)
        vectors = self.model.encode(self.chunks, normalize_embeddings=True, show_progress_bar=True)
        vectors = np.array(vectors).astype("float32")

        # FAISS index
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)

        # Save FAISS index
        faiss.write_index(self.index, self.vec_path)
        with open(self.version_path, "w", encoding="utf-8") as f:
            f.write(INDEX_VERSION)

    def load_chunks(self):
        if os.path.exists(self.chunk_cache):
            with open(self.chunk_cache, "rb") as f:
                self.chunks = pickle.load(f)

    def load_index(self):
        if os.path.exists(self.vec_path):
            self.index = faiss.read_index(self.vec_path)

    # Query top-k documents -> [{"text": ..., "score": cosine}]
    def search(self, query, k=3, q_vec=None):
        if self.index is None or not self.chunks:
            return []

        if q_vec is None:
            q_vec = self.model.encode([query], normalize_embeddings=True)
        q_vec = np.asarray(q_vec, dtype="float32").reshape(1, -1)
        D, I = self.index.search(q_vec, min(k, len(self.chunks)))

        return [{"text": self.chunks[i], "score": float(d)}
                for d, i in zip(D[0], I[0]) if i != -1]