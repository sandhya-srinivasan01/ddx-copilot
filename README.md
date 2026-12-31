# Common & Zebra Differential Diagnosis Copilot

Multi-agent LangGraph clinical reasoning pipeline combining zero-regex structured extraction, multi-corpus hybrid retrieval (dense embeddings + BM25), and an adversarial critic loop.

## Corpora
- `general_clinical_reference`: Open-access clinical reviews from Europe PMC.
- `europe_pmc_case_report`: Open-access case reports from Europe PMC.
- `orphanet_monograph`: Rare-disease phenotype profiles from Orphadata.
- `eval/medqa_vignettes.jsonl`: Ground-truth diagnostic vignettes for evaluation.

## Pipeline (`src/graph.py`)
1. `intake`: Extracts a typed `ClinicalProfile` from free text.
2. `retrieve`: Queries all three corpora with per-corpus normalized dense + BM25 scores.
3. `synthesize`: Drafts ranked `DiagnosisCandidate` items grounded in retrieved `doc_id` values.
4. `critic`: Challenges candidates against pertinent negatives and optionally triggers one targeted follow-up retrieval round.
