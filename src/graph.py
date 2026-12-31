import os
from typing import TypedDict
from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

from src.agents import (
    GeminiStructuredClient,
    critique_differential,
    extract_clinical_profile,
    synthesize_differential,
)
from src.hybrid_rag import MultiCorpusHybridRAG
from src.schemas import ClinicalProfile, CriticReview, DiagnosisCandidate, RetrievedDocument

load_dotenv()

class DiagnosticState(TypedDict, total=False):
    case_id: str
    vignette: str
    profile: ClinicalProfile
    evidence: list[RetrievedDocument]
    candidates: list[DiagnosisCandidate]
    critic_review: CriticReview
    retrieval_rounds: int

def _ground_candidates(
    candidates: list[DiagnosisCandidate],
    evidence: list[RetrievedDocument],
) -> tuple[list[DiagnosisCandidate], list[str]]:
    valid_ids = {doc.doc_id for doc in evidence}
    dropped: list[str] = []
    grounded: list[DiagnosisCandidate] = []

    for cand in candidates:
        kept = [doc_id for doc_id in cand.cited_doc_ids if doc_id in valid_ids]
        missing = [doc_id for doc_id in cand.cited_doc_ids if doc_id not in valid_ids]
        dropped.extend(missing)
        grounded.append(cand.model_copy(update={"cited_doc_ids": kept}))

    return grounded, dropped

def build_ddx_graph(
    rag: MultiCorpusHybridRAG | None = None,
    llm: GeminiStructuredClient | None = None,
):
    retriever = rag or MultiCorpusHybridRAG()
    client = llm or GeminiStructuredClient()
    top_k = int(os.getenv("TOP_K_PER_CORPUS", "5"))

    def intake_node(state: DiagnosticState) -> DiagnosticState:
        profile = extract_clinical_profile(client, state["vignette"])
        return {"profile": profile, "retrieval_rounds": 0}

    def retrieve_node(state: DiagnosticState) -> DiagnosticState:
        profile = state["profile"]
        query = (
            f"{profile.chief_complaint_and_timeline}. "
            f"Findings: {', '.join(profile.positive_phenotypes)}. "
            f"Labs/imaging: {', '.join(profile.abnormal_labs_and_imaging)}. "
            f"Negatives: {', '.join(profile.pertinent_negatives)}."
        )
        new_docs = retriever.search_all_corpora(query, top_k_per_corpus=top_k)
        existing = {d.doc_id: d for d in state.get("evidence", [])}
        for doc in new_docs:
            if doc.doc_id not in existing or doc.hybrid_score > existing[doc.doc_id].hybrid_score:
                existing[doc.doc_id] = doc
        merged = sorted(existing.values(), key=lambda d: d.hybrid_score, reverse=True)
        return {
            "evidence": merged,
            "retrieval_rounds": state.get("retrieval_rounds", 0) + 1,
        }

    def synthesize_node(state: DiagnosticState) -> DiagnosticState:
        candidates = synthesize_differential(client, state["profile"], state["evidence"])
        return {"candidates": candidates}

    def critic_node(state: DiagnosticState) -> DiagnosticState:
        allow_followup = state.get("retrieval_rounds", 0) < 2
        review = critique_differential(
            client=client,
            profile=state["profile"],
            candidates=state["candidates"],
            evidence=state["evidence"],
            allow_followup_retrieval=allow_followup,
        )

        valid_ids = {d.doc_id for d in state.get("evidence", [])}
        ordered = sorted(review.refined_candidates, key=lambda c: c.rank)
        ungrounded_citations: dict[str, list[str]] = {}

        for idx, cand in enumerate(ordered, start=1):
            cand.rank = idx
            grounded = [doc_id for doc_id in cand.cited_doc_ids if doc_id in valid_ids]
            dropped = [doc_id for doc_id in cand.cited_doc_ids if doc_id not in valid_ids]
            if dropped:
                ungrounded_citations[cand.disease_name] = dropped
            cand.cited_doc_ids = grounded

        review.refined_candidates = ordered
        return {
            "critic_review": review,
            "ungrounded_citations": ungrounded_citations,
        }


    def followup_retrieve_node(state: DiagnosticState) -> DiagnosticState:
        query = state["critic_review"].targeted_followup_query.strip()
        if not query:
            return {}
        extra_docs = retriever.search_all_corpora(query, top_k_per_corpus=top_k)
        existing = {d.doc_id: d for d in state.get("evidence", [])}
        for doc in extra_docs:
            if doc.doc_id not in existing or doc.hybrid_score > existing[doc.doc_id].hybrid_score:
                existing[doc.doc_id] = doc
        merged = sorted(existing.values(), key=lambda d: d.hybrid_score, reverse=True)
        return {
            "evidence": merged,
            "retrieval_rounds": state.get("retrieval_rounds", 0) + 1,
        }

    def route_after_critic(state: DiagnosticState) -> str:
        review = state.get("critic_review")
        if (
            review
            and review.needs_second_retrieval
            and review.targeted_followup_query.strip()
            and state.get("retrieval_rounds", 0) < 2
        ):
            return "followup_retrieve"
        return "done"

    graph = StateGraph(DiagnosticState)
    graph.add_node("intake", intake_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("critic", critic_node)
    graph.add_node("followup_retrieve", followup_retrieve_node)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "retrieve")
    graph.add_edge("retrieve", "synthesize")
    graph.add_edge("synthesize", "critic")
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {"followup_retrieve": "followup_retrieve", "done": END},
    )
    graph.add_edge("followup_retrieve", "synthesize")

    return graph.compile()
