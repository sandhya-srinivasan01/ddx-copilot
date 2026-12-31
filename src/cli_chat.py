from dotenv import load_dotenv

from src.agents import GeminiStructuredClient
from src.graph import build_ddx_graph
from src.hybrid_rag import MultiCorpusHybridRAG

load_dotenv()

def _print_state_summary(state: dict) -> None:
    profile = state.get("profile")
    if profile:
        print("\n--- Extracted Profile ---")
        print(f"Demographics: {profile.patient_demographics}")
        print(f"Timeline: {profile.chief_complaint_and_timeline}")
        print(f"Findings: {', '.join(profile.positive_phenotypes)}")
        print(f"Negatives: {', '.join(profile.pertinent_negatives)}")
        print(f"Labs/Imaging: {', '.join(profile.abnormal_labs_and_imaging)}")

    review = state.get("critic_review")
    candidates = sorted(
        review.refined_candidates if review else state.get("candidates", []),
        key=lambda c: c.rank,
    )
    print("\n--- Ranked Differential ---")
    for cand in candidates:
        print(
            f"{cand.rank}. {cand.disease_name} [{cand.confidence}] "
            f"| cites: {', '.join(cand.cited_doc_ids)}"
        )
        print(f"   Tests: {', '.join(cand.recommended_confirmatory_tests)}")

    if review and review.critique_notes:
        print("\n--- Critic Notes ---")
        for note in review.critique_notes:
            print(f"- {note}")
    print(f"\nRetrieval rounds: {state.get('retrieval_rounds', 0)}\n")

def main() -> None:
    print("Loading multi-corpus hybrid RAG index...")
    rag = MultiCorpusHybridRAG()
    llm = GeminiStructuredClient()
    graph = build_ddx_graph(rag=rag, llm=llm)
    print("Ready. Paste a clinical vignette (type 'exit' or 'quit' to stop).\n")

    case_num = 1
    while True:
        vignette = input(f"Case #{case_num}> ").strip()
        if not vignette:
            continue
        if vignette.lower() in {"exit", "quit"}:
            break

        state: dict = {
            "case_id": f"LIVE-{case_num:03d}",
            "vignette": vignette,
            "evidence": [],
            "candidates": [],
            "retrieval_rounds": 0,
        }

        for update in graph.stream(state, stream_mode="updates"):
            for node_name, delta in update.items():
                print(f"[node: {node_name}]")
                state.update(delta)

        _print_state_summary(state)
        case_num += 1

if __name__ == "__main__":
    main()
