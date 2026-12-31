import argparse
import json
from pathlib import Path
from dotenv import load_dotenv

from src.agents import GeminiStructuredClient
from src.graph import build_ddx_graph
from src.hybrid_rag import MultiCorpusHybridRAG

load_dotenv()

REPORTS_DIR = Path("data/reports")

def format_markdown_report(case_id: str, vignette: str, state: dict) -> str:
    profile = state.get("profile")
    review = state.get("critic_review")
    candidates = sorted(
        review.refined_candidates if review else state.get("candidates", []),
        key=lambda c: c.rank,
    )

    lines = [
        f"# Differential Diagnosis Report: {case_id}",
        "",
        "## Input Vignette",
        vignette.strip(),
        "",
    ]

    if profile:
        lines.extend(
            [
                "## Extracted Clinical Profile",
                f"- **Demographics:** {profile.patient_demographics}",
                f"- **Timeline:** {profile.chief_complaint_and_timeline}",
                f"- **Positive Phenotypes:** {', '.join(profile.positive_phenotypes) or 'None listed'}",
                f"- **Pertinent Negatives:** {', '.join(profile.pertinent_negatives) or 'None listed'}",
                f"- **Abnormal Labs & Imaging:** {', '.join(profile.abnormal_labs_and_imaging) or 'None listed'}",
                f"- **Organ Systems:** {', '.join(profile.affected_organ_systems) or 'None listed'}",
                "",
            ]
        )

    lines.append("## Ranked Differential Diagnosis")
    for cand in candidates:
        lines.extend(
            [
                f"### {cand.rank}. {cand.disease_name} ({cand.confidence} confidence)",
                f"- **Citations:** {', '.join(cand.cited_doc_ids) or 'None'}",
                f"- **Supporting Evidence:** {'; '.join(cand.supporting_evidence) or 'None'}",
                f"- **Contradictions / Missing Clues:** {'; '.join(cand.contradicting_or_missing_clues) or 'None'}",
                f"- **Recommended Confirmatory Tests:** {'; '.join(cand.recommended_confirmatory_tests) or 'None'}",
                "",
            ]
        )

    if review and review.critique_notes:
        lines.extend(
            [
                "## Adversarial Critic Notes",
                f"- **Retrieval Rounds:** {state.get('retrieval_rounds', 1)}",
                f"- **Follow-up Query:** {review.targeted_followup_query or 'None'}",
                *[f"- {note}" for note in review.critique_notes],
                "",
            ]
        )

    return "\n".join(lines)

def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single differential diagnosis case.")
    parser.add_argument("--case-id", default="CUSTOM-001")
    parser.add_argument("--vignette", required=True)
    args = parser.parse_args()

    rag = MultiCorpusHybridRAG()
    llm = GeminiStructuredClient()
    graph = build_ddx_graph(rag=rag, llm=llm)

    state = graph.invoke(
        {
            "case_id": args.case_id,
            "vignette": args.vignette,
            "evidence": [],
            "candidates": [],
            "retrieval_rounds": 0,
        }
    )

    report = format_markdown_report(args.case_id, args.vignette, state)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / f"{args.case_id}.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"Saved report to {out_path}")

if __name__ == "__main__":
    main()
