import json
from pathlib import Path
import requests
from datasets import load_dataset

DATA_DIR = Path("data")
EPMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
ORPHADATA_URL = "https://api.orphadata.com"

def fetch_europe_pmc_corpus(
    queries: list[str], doc_type: str, corpus_name: str, page_size: int = 20
) -> list[dict]:
    records = []
    seen_ids = set()
    filter_clause = (
        '("case report" OR "case presentation")'
        if doc_type == "case_report"
        else '("clinical review" OR "differential diagnosis")'
    )
    for q in queries:
        params = {
            "query": f"({q}) AND {filter_clause} AND OPEN_ACCESS:Y",
            "resultType": "core",
            "format": "json",
            "pageSize": page_size,
        }
        resp = requests.get(EPMC_URL, params=params, timeout=30)
        resp.raise_for_status()
        for item in resp.json().get("resultList", {}).get("result", []):
            pmid = item.get("pmid") or item.get("id")
            abstract = (item.get("abstractText") or "").strip()
            if not pmid or pmid in seen_ids or len(abstract) < 150:
                continue
            seen_ids.add(pmid)
            records.append(
                {
                    "doc_id": f"{corpus_name[:4].upper()}-{pmid}",
                    "corpus": corpus_name,
                    "title": item.get("title", "").strip(),
                    "text": abstract,
                    "metadata": {"pmid": pmid, "pub_year": item.get("pubYear", "")},
                }
            )
    return records

def fetch_orphadata_profiles(limit: int = 150) -> list[dict]:
    resp = requests.get(f"{ORPHADATA_URL}/rd-phenotypes/orphacodes", timeout=30)
    resp.raise_for_status()
    items = resp.json().get("data", {}).get("results", [])[:limit]
    profiles = []
    for entry in items:
        code = entry.get("ORPHAcode")
        name = entry.get("Preferred term", "")
        if not code or not name:
            continue
        detail = requests.get(f"{ORPHADATA_URL}/rd-phenotypes/orphacodes/{code}", timeout=20)
        if detail.status_code != 200:
            continue
        disorder = detail.json().get("data", {}).get("results", {})
        phenotypes = [
            f"{h.get('HPO', {}).get('HPOTerm', '')} ({h.get('HPOFrequency', '')})"
            for h in disorder.get("HPO", [])
            if h.get("HPO", {}).get("HPOTerm")
        ]
        if not phenotypes:
            continue
        profiles.append(
            {
                "doc_id": f"ORPHA-{code}",
                "corpus": "orphanet_monograph",
                "title": f"{name} (ORPHA:{code})",
                "text": f"Disease: {name}. Phenotypes: " + "; ".join(phenotypes),
                "metadata": {"orphacode": code},
            }
        )
    return profiles

def fetch_medqa_eval_cases(limit: int = 50) -> list[dict]:
    ds = load_dataset("openlifescienceai/medqa", split="test")
    cases = []
    for idx, row in enumerate(ds):
        q_text = row.get("Question") or row.get("question") or ""
        answer = row.get("Correct Answer") or row.get("answer") or ""
        if "year-old" not in q_text.lower():
            continue
        cases.append(
            {
                "case_id": f"MEDQA-{idx:04d}",
                "vignette": q_text.strip(),
                "ground_truth_answer": answer.strip(),
            }
        )
        if len(cases) >= limit:
            break
    return cases

def save_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    topics = [
        "myocarditis pericarditis acute coronary",
        "stroke multiple sclerosis Guillain-Barre",
        "cirrhosis autoimmune hepatitis pancreatitis",
        "lupus vasculitis rheumatoid arthritis",
        "pulmonary embolism interstitial lung",
        "Wilson disease hemochromatosis amyloidosis",
    ]
    save_jsonl(
        fetch_europe_pmc_corpus(topics, "review", "general_clinical_reference"),
        DATA_DIR / "general_reference" / "clinical_reviews.jsonl",
    )
    save_jsonl(
        fetch_europe_pmc_corpus(topics, "case_report", "europe_pmc_case_report"),
        DATA_DIR / "case_reports" / "europe_pmc_cases.jsonl",
    )
    save_jsonl(
        fetch_orphadata_profiles(limit=150),
        DATA_DIR / "orphanet" / "orphadata_profiles.jsonl",
    )
    save_jsonl(
        fetch_medqa_eval_cases(limit=50),
        DATA_DIR / "eval" / "medqa_vignettes.jsonl",
    )
