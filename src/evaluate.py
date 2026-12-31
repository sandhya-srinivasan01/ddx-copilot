import json
from pathlib import Path
from dotenv import load_dotenv

from src.agents import GeminiStructuredClient
from src.graph import build_ddx_graph
from src.hybrid_rag import MultiCorpusHybridRAG

load_dotenv()

EVAL_PATH = Path("data/eval/medqa_vignettes.jsonl")
REPORT_PATH = Path("data/eval/ddx_eval_results.jsonl")

def _normalize(text: str) -> str:
    return " ".join(text.lower().strip().split())

def _is_match(candidate_name: str, truth: str) -> bool:
    c = _normalize(candidate_name)
    t = _normalize(truth)
    if not c or not t:
        return False
    return t in c or c in t

def run_evaluation(limit: int = 20) -> dict:
    if not EVAL_PATH.exists():
        raise FileNotFoundError(f"Missing evaluation dataset at {EVAL_PATH}")

    rag = MultiCorpusHybridRAG()
    llm = GeminiStructuredClient()
    graph = build_ddx_graph(rag=rag, llm=llm)

    valid_doc_ids = {rec["doc_id"] for rec in rag.records}

    cases = []
    with EVAL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))
            if len(cases) >= limit:
                break

    top1_hits = 0
    top3_hits = 0
    total_candidates = 0
    grounded_candidates = 0
    followup_triggers = 0
    results = []

    for case in cases:
        state = graph.invoke(
            {
                "case_id": case["case_id"],
                "vignette": case["vignette"],
                "evidence": [],
                "candidates": [],
                "retrieval_rounds": 0,
            }
        )
        review = state.get("critic_review")
        candidates = review.refined_candidates if review else state.get("candidates", [])
        candidates = sorted(candidates, key=lambda c: c.rank)

        truth = case.get("ground_truth_answer", "")
        names = [c.disease_name for c in candidates]

        hit1 = bool(names and _is_match(names[0], truth))
        hit3 = any(_is_match(name, truth) for name in names[:3])
        top1_hits += int(hit1)
        top3_hits += int(hit3)

        for cand in candidates:
            total_candidates += 1
            if cand.cited_doc_ids and all(doc_id in valid_doc_ids for doc_id in cand.cited_doc_ids):
                grounded_candidates += 1

        if state.get("retrieval_rounds", 0) > 1:
            followup_triggers += 1

        results.append(
            {
                "case_id": case["case_id"],
                "ground_truth": truth,
                "top1_hit": hit1,
                "top3_hit": hit3,
                "retrieval_rounds": state.get("retrieval_rounds", 0),
                "candidates": [c.model_dump() for c in candidates],
            }
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", encoding="utf-8") as out:
        for row in results:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    n = max(len(cases), 1)
    summary = {
        "cases_evaluated": len(cases),
        "top1_accuracy": round(top1_hits / n, 4),
        "top3_recall": round(top3_hits / n, 4),
        "citation_grounding_rate": round(grounded_candidates / max(total_candidates, 1), 4),
        "followup_retrieval_rate": round(followup_triggers / n, 4),
        "report_path": str(REPORT_PATH),
    }
    return summary

if __name__ == "__main__":
    summary = run_evaluation(limit=20)
    print(json.dumps(summary, indent=2))
