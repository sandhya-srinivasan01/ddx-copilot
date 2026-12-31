from collections import Counter
from dotenv import load_dotenv

from src.agents import GeminiStructuredClient
from src.graph import build_ddx_graph
from src.hybrid_rag import MultiCorpusHybridRAG

load_dotenv()

SMOKE_CASES = [
    (
        "SMOKE-COMMON",
        "42-year-old man with 2 days of sharp pleuritic chest pain worse when lying flat, "
        "relieved by leaning forward, diffuse ST elevation, normal troponin trend.",
    ),
    (
        "SMOKE-ZEBRA",
        "24-year-old woman with progressive dysarthria, dystonia, elevated AST/ALT, "
        "low ceruloplasmin, and Kayser-Fleischer rings on slit-lamp exam.",
    ),
    (
        "SMOKE-OVERLAP",
        "36-year-old woman with subacute fatigue, jaundice, arthralgias, fluctuating "
        "transaminases, and borderline autoimmune markers.",
    ),
]

def _record_corpus(rec) -> str:
    if isinstance(rec, dict):
        meta = rec.get("metadata")
        return (
            rec.get("corpus")
            or (meta.get("corpus") if isinstance(meta, dict) else None)
            or rec.get("source")
            or "unknown"
        )
    meta = getattr(rec, "metadata", None)
    return (
        getattr(rec, "corpus", None)
        or (meta.get("corpus") if isinstance(meta, dict) else None)
        or getattr(rec, "source", None)
        or "unknown"
    )

def main() -> None:
    rag = MultiCorpusHybridRAG()
    corpus_counts = Counter(_record_corpus(rec) for rec in rag.records)
    print("Corpus counts:", dict(corpus_counts))

    llm = GeminiStructuredClient()
    graph = build_ddx_graph(rag=rag, llm=llm)

    for case_id, vignette in SMOKE_CASES:
        docs = rag.search_all_corpora(vignette, top_k_per_corpus=3)
        hit_corpora = Counter(d.corpus for d in docs)
        print(f"\n=== {case_id} | Top-9 corpus mix: {dict(hit_corpora)} ===")

        state = graph.invoke(
            {
                "case_id": case_id,
                "vignette": vignette,
                "evidence": [],
                "candidates": [],
                "retrieval_rounds": 0,
            }
        )
        review = state.get("critic_review")
        candidates = sorted(
            review.refined_candidates if review else state.get("candidates", []),
            key=lambda c: c.rank,
        )
        print(f"Rounds: {state.get('retrieval_rounds', 0)}")
        for c in candidates[:3]:
            print(f"  #{c.rank} {c.disease_name} ({c.confidence}) -> {c.cited_doc_ids}")

if __name__ == "__main__":
    main()
