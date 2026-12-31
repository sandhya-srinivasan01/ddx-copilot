from typing import Literal
from pydantic import BaseModel, Field

class ClinicalProfile(BaseModel):
    patient_demographics: str = Field(description="Age, sex, relevant background")
    chief_complaint_and_timeline: str = Field(description="Onset, duration, progression")
    positive_phenotypes: list[str] = Field(description="Confirmed symptoms and exam findings")
    pertinent_negatives: list[str] = Field(description="Absent symptoms or normal findings")
    abnormal_labs_and_imaging: list[str] = Field(description="Labs, imaging, biopsy, genetics")
    affected_organ_systems: list[str] = Field(description="Organ systems involved")

class RetrievedDocument(BaseModel):
    doc_id: str
    corpus: Literal[
        "general_clinical_reference",
        "europe_pmc_case_report",
        "orphanet_monograph",
    ]
    title: str
    text: str
    metadata: dict = Field(default_factory=dict)
    hybrid_score: float

class DiagnosisCandidate(BaseModel):
    disease_name: str
    rank: int
    confidence: Literal["high", "moderate", "low"]
    supporting_evidence: list[str]
    cited_doc_ids: list[str]
    contradicting_or_missing_clues: list[str]
    recommended_confirmatory_tests: list[str]

class CriticReview(BaseModel):
    needs_second_retrieval: bool = Field(
        default=False,
        description="True when top candidates remain tied and need a follow-up query",
    )
    targeted_followup_query: str = Field(default="")
    critique_notes: list[str]
    refined_candidates: list[DiagnosisCandidate]
