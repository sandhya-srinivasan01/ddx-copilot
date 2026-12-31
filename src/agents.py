import json
import os
import time
from typing import Any, Type, TypeVar
from pydantic import BaseModel
import requests

from src.schemas import ClinicalProfile, CriticReview, DiagnosisCandidate, RetrievedDocument

SchemaT = TypeVar("SchemaT", bound=BaseModel)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def _sanitize_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    defs = schema.get("$defs") or schema.get("definitions") or {}

    def _resolve(node: Any) -> Any:
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        if not isinstance(node, dict):
            return node

        if "$ref" in node:
            ref_name = node["$ref"].rsplit("/", 1)[-1]
            target = defs.get(ref_name, {})
            merged = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
            return _resolve(merged)

        nullable = False
        if "anyOf" in node:
            variants = [v for v in node["anyOf"] if v.get("type") != "null"]
            if len(variants) < len(node["anyOf"]):
                nullable = True
            if len(variants) == 1:
                base = {**variants[0], **{k: v for k, v in node.items() if k != "anyOf"}}
                if nullable:
                    base["nullable"] = True
                return _resolve(base)

        cleaned: dict[str, Any] = {}
        for k, v in node.items():
            if k in {"$defs", "definitions", "additionalProperties", "title", "default"}:
                continue
            cleaned[k] = _resolve(v)

        if "type" in cleaned and isinstance(cleaned["type"], str):
            cleaned["type"] = cleaned["type"].upper()
        if nullable:
            cleaned["nullable"] = True
        return cleaned

    return _resolve(schema)


class GeminiStructuredClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float | None = None,
        max_retries: int = 2,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
        self.timeout_s = timeout_s or float(os.getenv("GEMINI_TIMEOUT_S", "180"))
        self.max_retries = max_retries
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not set.")

    def generate_json(self, system_prompt: str, user_prompt: str, schema: Type[SchemaT]) -> SchemaT:
        url = f"{GEMINI_API_BASE}/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "responseSchema": _sanitize_gemini_schema(schema.model_json_schema()),
            },
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(
                    url,
                    params={"key": self.api_key},
                    json=payload,
                    timeout=self.timeout_s,
                )
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue
                if not resp.ok:
                    raise RuntimeError(f"Gemini {resp.status_code}: {resp.text[:1500]}")
                data = resp.json()
                parts = data["candidates"][0]["content"]["parts"]
                raw_text = "".join(p.get("text", "") for p in parts)
                return schema.model_validate(json.loads(raw_text))
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue
                raise

        raise RuntimeError(f"Gemini request failed after retries: {last_err}")


def _format_evidence(docs: list[RetrievedDocument], max_chars_per_doc: int = 900) -> str:
    blocks = []
    for doc in docs:
        snippet = doc.text[:max_chars_per_doc].strip()
        blocks.append(
            f"[{doc.doc_id} | {doc.corpus} | score={doc.hybrid_score}] {doc.title}\n{snippet}"
        )
    return "\n\n".join(blocks)


def extract_clinical_profile(client: GeminiStructuredClient, vignette: str) -> ClinicalProfile:
    system = (
        "You are a clinical intake specialist. Extract structured patient facts strictly from "
        "the vignette without inventing labs or diagnoses. Separate confirmed findings from "
        "pertinent negatives."
    )
    return client.generate_json(system, f"Case vignette:\n{vignette}", ClinicalProfile)


def synthesize_differential(
    client: GeminiStructuredClient,
    profile: ClinicalProfile,
    evidence: list[RetrievedDocument],
) -> list[DiagnosisCandidate]:
    class CandidateList(BaseModel):
        candidates: list[DiagnosisCandidate]

    system = (
        "You are an attending physician building a Common + Zebra differential diagnosis. "
        "Balance common conditions against rare mimics using the retrieved reviews, case reports, "
        "and Orphanet monographs. Every candidate must cite exact doc_ids from the evidence."
    )
    prompt = (
        f"Patient profile:\n{profile.model_dump_json(indent=2)}\n\n"
        f"Retrieved evidence:\n{_format_evidence(evidence)}\n\n"
        "Return 3 to 5 ranked DiagnosisCandidate entries."
    )
    return client.generate_json(system, prompt, CandidateList).candidates


def critique_differential(
    client: GeminiStructuredClient,
    profile: ClinicalProfile,
    candidates: list[DiagnosisCandidate],
    evidence: list[RetrievedDocument],
    allow_followup_retrieval: bool,
) -> CriticReview:
    system = (
        "You are an adversarial diagnostic critic. Challenge each candidate using pertinent "
        "negatives, missing obligate findings, timeline mismatches, and cited evidence gaps. "
        "Set needs_second_retrieval=True only if allow_followup_retrieval is True and top "
        "candidates remain closely tied on a discriminating feature."
    )
    prompt = (
        f"allow_followup_retrieval: {allow_followup_retrieval}\n"
        f"Patient profile:\n{profile.model_dump_json(indent=2)}\n\n"
        f"Current candidates:\n{[c.model_dump() for c in candidates]}\n\n"
        f"Evidence pool:\n{_format_evidence(evidence, max_chars_per_doc=500)}\n\n"
        "Produce refined_candidates ranked 1..N with concrete confirmatory tests."
    )
    return client.generate_json(system, prompt, CriticReview)
