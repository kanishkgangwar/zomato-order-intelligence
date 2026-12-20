import os
import math
from collections import Counter
from functools import lru_cache

import numpy as np
from app.support_common import tokens, read

EMBED = "sentence-transformers/all-MiniLM-L6-v2"
RERANK = "cross-encoder/ms-marco-MiniLM-L-6-v2"
STORE = "chroma_store"
CONFIG = "app/partD_config.json"


def split_text(text, limit=300):
    if len(text) <= limit:
        return [text]
    boundary = text.rfind(" ", 0, limit + 1)
    if boundary <= 0:
        boundary = limit
    return [text[:boundary]] + split_text(text[boundary:].lstrip(), limit)


class Index:
    def __init__(self, rebuild=False, preview=False):
        docs = read("data/help_center.json")
        self.policy = {d["doc_id"]: d["text"] for d in docs}
        assert len(self.policy) == 18
        self.ids = list(self.policy)
        self.docs = [f"{k}: {v}" for k, v in self.policy.items()]
        self.lengths = []
        for texts in (list(self.policy.values()), self.docs):
            counts = [len(split_text(t)) for t in texts]
            assert counts == [1] * 18
            self.lengths.append((max(map(len, texts)), sum(counts)))
        self.preview = preview
        self.tfidf = os.getenv("PARTD_TFIDF") == "1"
        self.skip = os.getenv("PARTD_SKIP_RERANK") == "1"
        self.embed_name = "TF-IDF" if self.tfidf else EMBED
        if self.tfidf:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.encoder = TfidfVectorizer(tokenizer=tokens, token_pattern=None).fit(self.docs)
            self.dim = len(self.encoder.vocabulary_)
        else:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(EMBED, device="cpu")
            self.dim = 384
        self.matrix = self.encode(self.docs)
        self.bags = [Counter(tokens(d)) for d in self.docs]
        self.df = Counter(t for bag in self.bags for t in bag)
        self.avg_len = np.mean([sum(b.values()) for b in self.bags])
        self.reranker = None
        if not preview:
            import chromadb
            client = chromadb.PersistentClient(path=STORE)
            name = "partd_policy_" + ("tfidf" if self.tfidf else "minilm")
            if rebuild:
                if name in [getattr(c, "name", c) for c in client.list_collections()]:
                    client.delete_collection(name)
                collection = client.create_collection(name, metadata={"hnsw:space": "cosine"},
                                                      embedding_function=None)
                collection.add(ids=self.ids, documents=self.docs, embeddings=self.matrix.tolist(),
                               metadatas=[{"category": k.split("-")[1]} for k in self.ids])
            self.collection = client.get_collection(name, embedding_function=None)
            assert self.collection.count() == len(self.ids)
            stored = self.collection.get(include=["documents"])
            assert dict(zip(stored["ids"], stored["documents"])) == dict(zip(self.ids, self.docs))

    def encode(self, texts):
        if self.tfidf:
            vectors = self.encoder.transform(texts).toarray()
        else:
            vectors = self.encoder.encode(texts, normalize_embeddings=True)
        norms = np.linalg.norm(vectors, axis=1)
        assert vectors.shape == (len(texts), self.dim)
        # Unseen TF-IDF queries have no evidence and must be refused.
        if len(texts) == 1 and self.tfidf and norms[0] == 0:
            return vectors
        np.testing.assert_allclose(norms, 1, atol=1e-6, rtol=0)
        return vectors

    @lru_cache(maxsize=64)
    def dense(self, question, category=None):
        vector = self.encode([question])[0]
        if not vector.any():
            return []
        ids = [k for k in self.ids if not category or k.split("-")[1] == category]
        if self.preview:
            pairs = [(k, float(self.matrix[self.ids.index(k)] @ vector)) for k in ids]
        else:
            args = {"where": {"category": category}} if category else {}
            result = self.collection.query(query_embeddings=[vector.tolist()], n_results=len(ids),
                                           include=["distances"], **args)
            pairs = [(k, 1-float(d)) for k, d in zip(result["ids"][0], result["distances"][0])]
        return sorted(pairs, key=lambda x: (-x[1], x[0]))[:10]

    def bm25(self, question):
        scores = {}
        for key, bag in zip(self.ids, self.bags):
            norm = 1.5 * (0.25 + 0.75 * sum(bag.values()) / self.avg_len)
            score = 0
            for t in tokens(question):
                idf = math.log(1 + (len(self.ids)-self.df[t]+0.5)/(self.df[t]+0.5))
                score += idf * bag[t] * 2.5 / (bag[t] + norm)
            if score > 0:
                scores[key] = score
        return sorted(scores, key=lambda k: (-scores[k], k))[:10]

    @lru_cache(maxsize=64)
    def rankings(self, question):
        dense = [k for k, score in self.dense(question)]
        bm = self.bm25(question)
        fused = Counter()
        for ranking in (dense, bm):
            for rank, key in enumerate(ranking, 1):
                fused[key] += 1 / (60 + rank)
        hybrid = sorted(fused, key=lambda k: (-fused[k], k))[:10]
        reranked = hybrid.copy()
        if not self.skip and hybrid:
            if self.reranker is None:
                from sentence_transformers import CrossEncoder
                self.reranker = CrossEncoder(RERANK, device="cpu")
            scores = self.reranker.predict([(question, f"{k}: {self.policy[k]}") for k in hybrid])
            reranked = [k for s, k in sorted(zip(np.asarray(scores).reshape(-1), hybrid),
                                             key=lambda p: (-p[0], p[1]))]
        return dict(dense=dense, BM25=bm, hybrid=hybrid, reranked=reranked)


@lru_cache(maxsize=1)
def get_index():
    return Index()
