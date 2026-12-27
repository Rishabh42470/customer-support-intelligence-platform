import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from data.knowledge_base import DOCUMENTS

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.48

class RAGAssistant:
    def __init__(self):
        self.encoder = SentenceTransformer(EMBEDDING_MODEL)
        texts = [d["text"] for d in DOCUMENTS]
        vectors = self.encoder.encode(texts, convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def retrieve(self, question, top_k=2):
        if not question.strip(): return []
        vector = self.encoder.encode([question], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        scores, indices = self.index.search(vector, top_k)
        found = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and float(score) >= SIMILARITY_THRESHOLD:
                doc = DOCUMENTS[int(idx)]
                found.append({"id": doc["id"], "topic": doc["topic"], "text": doc["text"], "similarity": round(float(score), 4)})
        return found

    def answer(self, question, top_k=2):
        docs = self.retrieve(question, top_k)
        if not docs:
            return {"question": question, "answer": "I don't have enough information in the available knowledge base to answer this. Please contact support.", "sources": []}
        return {"question": question, "answer": "\n\n".join(d["text"] for d in docs),
                "sources": [{"id": d["id"], "topic": d["topic"], "similarity": d["similarity"]} for d in docs]}
