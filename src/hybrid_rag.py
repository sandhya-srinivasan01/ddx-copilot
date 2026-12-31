import json
import os
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.schemas import RetrievedDocument

DATA_DIR = Path("data")
CORPUS_FILES = {
    "general_clinical_reference": DATA_DIR / "general_reference" / "clinical_reviews.jsonl",
    "europe_pmc_case_report": DATA_DIR / "case_reports" / "europe_pmc_cases.jsonl",
    "orphanet_monograph": DATA_DIR / "orphanet" / "orphadata_profiles.jsonl",
}

def _tokenize(text: str) -> list[str]:
    return [tok.strip(".,:;!?()[]{}\"'").lower() for tok in text.split() if tok.strip()]

class MultiCorpusHybridRAG:
    def __init__(self, embedding_model: str | None = None, alpha: float = 0.65) -> None:
        model_name = embedding_model or os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        self.alpha = alpha
        self.encoder = SentenceTransformer(model_name)
        self.records: list[dict] = []
        self.corpus_indices: dict[str, list[int]] = {k: [] for k in CORPUS_FILES}
        self.bm25_by_corpus: dict[str, BM25Okapi] = {}
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._load_and_index()

    def _load_and_index(self) -> None:
        texts_for_embed: list[str] = []
        tokens_by_corpus: dict[str, list[list[str]]] = {k: [] for k in CORPUS_FILES}

        for corpus_name, path in CORPUS_FILES.items():
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    idx = len(self.records)
                    self.records.append(rec)
                    self.corpus_indices[corpus_name].append(idx)
                    combined = f"{rec.get('title', '')}. {rec.get('text', '')}"
                    texts_for_embed.append(combined)
                    tokens_by_corpus[corpus_name].append(_tokenize(combined))

        if texts_for_embed:
            emb = self.encoder.encode(texts_for_embed, normalize_embeddings=True, show_progress_bar=False)
            self.embeddings = np.asarray(emb, dtype=np.float32)

        for corpus_name, doc_tokens in tokens_by_corpus.items():
            if doc_tokens:
                self.bm25_by_corpus[corpus_name] = BM25Okapi(doc_tokens)

    @staticmethod
    def _normalize(scores: np.ndarray) -> np.ndarray:
        if scores.size == 0:
            return scores
        span = float(scores.max() - scores.min())
        if span == 0.0:
            return np.zeros_like(scores, dtype=np.float32)
        return (scores - scores.min()) / span

    def search_corpus(self, corpus_name: str, query: str, top_k: int = 5) -> list[RetrievedDocument]:
        indices = self.corpus_indices.get(corpus_name, [])
        if not indices or self.embeddings.size == 0:
            return []

        q_emb = self.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        dense_scores = self.embeddings[indices] @ q_emb

        bm25 = self.bm25_by_corpus.get(corpus_name)
        if bm25 is not None:
            bm25_scores = np.asarray(bm25.get_scores(_tokenize(query)), dtype=np.float32)
        else:
            bm25_scores = np.zeros_like(dense_scores, dtype=np.float32)

        combined = self.alpha * self._normalize(dense_scores) + (1.0 - self.alpha) * self._normalize(bm25_scores)
        order = np.argsort(-combined)[:top_k]

        results: list[RetrievedDocument] = []
        for pos in order:
            rec_idx = indices[int(pos)]
            rec = self.records[rec_idx]
            results.append(
                RetrievedDocument(
                    doc_id=rec["doc_id"],
                    corpus=rec["corpus"],
                    title=rec.get("title", ""),
                    text=rec.get("text", ""),
                    metadata=rec.get("metadata", {}),
                    hybrid_score=round(float(combined[int(pos)]), 4),
                )
            )
        return results

    def search_all_corpora(self, query: str, top_k_per_corpus: int = 5) -> list[RetrievedDocument]:
        merged: list[RetrievedDocument] = []
        for corpus_name in CORPUS_FILES:
            merged.extend(self.search_corpus(corpus_name, query, top_k=top_k_per_corpus))
        merged.sort(key=lambda d: d.hybrid_score, reverse=True)
        return merged
