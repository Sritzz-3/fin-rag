# Fin-RAG: verified question answering over annual reports

A retrieval-augmented question-answering system for company annual reports (HDFC Bank FY2024-FY2026 and American Express 2023-2025). Every answer carries page-level citations, and every figure in an answer is checked against the cited text before it is shown. If the documents do not contain the answer, or the answer cannot be verified, the system says so instead of guessing.

Everything runs locally on a MacBook Air (Apple M5, 16 GB): local embedding model, local reranker, local LLM through Ollama.

## What it does

```text
Q: What was American Express's total billed business in 2025?
A: American Express's total billed business in 2025 was $1,669.8 billion. (AMEX FY2025 p.61)

Q: What was ICICI Bank's gross NPA ratio in FY2025?
A: Not found in the documents (no report covers the company or year asked about).
```

## Architecture

```mermaid
flowchart TD
    Q["Question"] --> P["Plan: detect company and year"]
    P -->|"unknown company or year"| R1["Refuse: no report covers it"]
    P --> RT["Retrieve per company and year: BM25 + dense search, merged with RRF, top 30"]
    RT --> RR["Cross-encoder rerank, keep top 5"]
    RR --> G["Generate answer with numbered citations, local LLM"]
    G --> V{"Verify: is every figure in a cited chunk?"}
    V -->|"pass"| F["Answer with page citations"]
    V -->|"wrong chunk number, figure found elsewhere"| RP["Re-link citation to the chunk that has the figure"]
    RP --> F
    V -->|"fail, first attempt"| G
    V -->|"fail twice"| R2["Refuse: could not verify"]
```

| Stage | Implementation |
|---|---|
| Parsing | PyMuPDF; tables extracted as markdown, junk tables dropped, ligatures and the rupee sign repaired, table captions attached |
| Chunking | 800-token chunks with 100-token overlap (counted with the embedding model's tokenizer); long tables split by rows with the header repeated; every chunk labelled `[COMPANY \| FY \| page \| type]` |
| Embeddings and store | `BAAI/bge-m3` (8,192-token input), ChromaDB with company, year, page and type metadata |
| Retrieval | BM25 (`rank-bm25`) and dense search, merged with Reciprocal Rank Fusion, filtered by company and year |
| Reranking | `BAAI/bge-reranker-v2-m3` cross-encoder |
| Agent | LangGraph: plan, retrieve, generate, verify, finalize |
| LLM | `qwen2.5:7b` through Ollama, temperature 0 |
| Serving | FastAPI (`/ask`, `/health`, query log), Streamlit UI, Docker for the UI |
| Quality gate | pytest unit tests and an evaluation gate in GitHub Actions |

## How the agent works

1. **Plan.** Rules detect the company ("HDFC", "American Express") and the year ("FY2025", "March 31, 2025", "2023 to 2025"). A range becomes one search per year. If a year has no report of its own, the next year's report is used, because it contains the prior-year comparison column. A question about a company or year we hold no report for is refused before any search.
2. **Retrieve.** Hybrid search per company-year, then cross-encoder reranking.
3. **Generate.** The LLM sees numbered chunks and must cite them as `[n]`.
4. **Verify.** Every number in the answer must appear in a cited chunk (dates such as "March 31" are not treated as figures, and a difference of two cited figures is allowed). If the model cited the wrong chunk number but the figure exists in another retrieved chunk, the citation is re-linked. Otherwise the answer is regenerated once with the problems listed, and then refused.
5. **Finalize.** `[2]` becomes `(HDFC FY2025 p.204)`.

## Evaluation

Two question sets, both with answers copied from the PDFs and checked against the indexed pages:

- **Development set** (`eval/gold_set.jsonl`): 18 HDFC questions (13 factual and numeric, 2 multi-hop, 3 unanswerable). The agent was tuned on it, so it is optimistic.
- **Held-out set** (`eval/heldout_set.jsonl`): 16 questions across both companies (13 answerable, 3 unanswerable, including a competitor that is named in the report but whose figures are not). Answers were written from the PDFs before the system ran on them, and the code was frozen with the git tag `heldout-frozen`. Fixes made afterwards (tag `v3-agent`) are tuned on it.

Metrics are computed by code, with no LLM judge: **retrieval hit@5** (the answer's figures appear in the retrieved text; a lenient check), **answer correct** (the gold figures appear in the answer), **correct refusals** (unanswerable questions refused), and **valid citations** (the cited page contains the gold figure).

### Development set (HDFC only, 18 questions, tuned)

| Setup | Hit@5 | Answer correct | Refusals | Valid citations | Sec/question |
|---|---|---|---|---|---|
| Dense only | 87% | 60% | 100% | 69% | 15 |
| + Hybrid (BM25 + RRF) | 93% | 67% | 100% | 71% | 15 |
| + Reranker | 100% | 80% | 100% | 86% | 37 |
| + Agent (year routing, citation verification) | 100% | 100% | 100% | 100% | 36-59 |

### Held-out set (both companies, 16 questions, 13 answerable)

| Setup | Hit@5 | Answer correct | Refusals | Valid citations | Answered | Sec/question |
|---|---|---|---|---|---|---|
| Dense only | 77% | 62% (8/13) | 100% | 50% | 10/13 | 17 |
| + Hybrid | 62% | 54% (7/13) | 67% | 27% | 11/13 | 15 |
| + Reranker | 85% | 77% (10/13) | 100% | 27% | 11/13 | 53 |
| Agent v2 (frozen before seeing the questions) | 85% | 69% (9/13) | 100% | 83% | 12/13 | 36 |
| Agent v3 (citation repair and prompt rules, tuned after seeing them) | 85% | 77% (10/13) | 100% | 83% | 12/13 | 67 |

What the held-out numbers show:

- **The reranker is the largest gain on unseen data** (62% to 77% correct).
- **Hybrid search hurt** once a second company was added: BM25 matches generic phrases such as "total assets" across both companies. The agent filters by company and year before searching, which is the likely fix, but this was not isolated in a separate experiment.
- **The agent did not beat plain reranking on accuracy** (both 77% on 13 questions, which is within noise). Its contribution is trustworthy output: 83% of citations point to a page containing the figure, against 27% for the reranker, and unverifiable answers are refused.
- With 13 answerable questions, one question is worth about 8 percentage points. These are indications, not statistically significant differences.

### RAGAS (held-out set, local judge)

| Faithfulness | Answer relevancy | Context recall | Context precision |
|---|---|---|---|
| pending | pending | pending | pending |

The judge is the same 7B model that wrote the answers, so scores are noisy and somewhat biased; a stronger judge through an API is the upgrade path. RAGAS faithfulness also cannot catch the failure type described below, because those answers are faithful to their sources.

## Failure analysis (held-out set)

| Question | What happened | Cause |
|---|---|---|
| AmEx total assets | Answered $291,886 million | That page is a table of **average** balances; the year-end figure ($300,052 million) is on the balance sheet page, which was not retrieved |
| HDFC balance sheet size | Answered US $10.83 billion | The sentence is about the bank's **International Business**; the whole-bank figure is on a highlights page that is hard to retrieve |
| AmEx revenue 2023 to 2025 | Said "increased by 10%" | The 10% is another year's growth; the model did not use the two actual values |
| AmEx billed business | Refused (v2) | The model cited the wrong chunk number; fixed in v3 by re-linking the citation |

The main lesson: **the verifier proves a figure is in the cited text, not that it is the right figure** (right measure, right scope, right comparison). Only a gold set with verified answers catches this class of error.

## CI

GitHub Actions runs on every push and pull request:

1. **Unit tests** (`tests/test_logic.py`): company and year detection, refusal rules, number extraction, verifier and citation repair, validity of the question files. The heavy models are stubbed, so this runs in seconds.
2. **Evaluation gate** (`eval/gate.py`): fails if the committed evaluation results fall below thresholds (dev set at least 90% correct; held-out at least 70% correct; 100% correct refusals; at least 80-90% valid citations), or if the answering code or question files changed since the results were produced (a fingerprint stored in `eval/results/manifest.json`).

GitHub's runners have no GPU, models or PDFs, so the full pipeline cannot be re-run in CI. The gate therefore enforces that results are present, current and above threshold. In a team setting, the next step would be a model-API judge or a self-hosted runner that re-runs the evaluation on every pull request.

## Limitations

- Small question sets (18 and 16); the development set is tuned and the held-out set has since been used for fixes. A fresh set is needed for any further claim.
- The verifier checks that figures are present in the cited text, not that they are the right ones.
- Retrieval of infographic-style summary pages (many unrelated figures in one chunk) is weak. Section-aware chunk labels are the planned fix.
- Company and year detection is rule-based, so unusual phrasings can slip through; the held-out refusal of an unlisted competitor relies on the model.
- Multi-year comparisons are slow and error-prone with a 7B model; per-year sub-questions are the planned fix.
- Latency is 30-70 seconds per question on a fanless laptop and varies with thermal state.
- Source PDFs are not included (copyright); the evaluation results include short excerpts of the reports.

## Repository layout

```text
src/ingestion/   parse.py, chunk.py, index.py
src/retrieval/   dense.py, hybrid.py, rerank.py
src/agent/       graph.py            LangGraph agent (plan, retrieve, generate, verify, finalize)
src/rag/         naive.py            baselines: dense, hybrid, rerank
src/api/         main.py             FastAPI service
app/             streamlit_app.py    chat UI
eval/            gold_set.jsonl, heldout_set.jsonl, run_eval.py, gate.py, ragas_judge.py, results/
tests/           test_logic.py
.github/workflows/ci.yml
Dockerfile.ui, docker-compose.yml
```

## Run it yourself

Apple Silicon is assumed (`device="mps"` in the code); change it to `cpu` or `cuda` elsewhere.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:7b

# Download the reports into data/raw/ and name them <company>_<year>.pdf:
#   hdfc_2024.pdf, hdfc_2025.pdf, hdfc_2026.pdf   (investor relations page of HDFC Bank)
#   amex_2023.pdf, amex_2024.pdf, amex_2025.pdf   (investor relations page of American Express)

python -m src.ingestion.index                      # parse, chunk, embed, store (about 1 hour)
python -m src.agent.graph "What was HDFC Bank's gross NPA ratio in FY2025?"

uvicorn src.api.main:app --port 8000               # API
streamlit run app/streamlit_app.py                 # UI at http://localhost:8501
docker compose up --build                          # UI in a container (API stays on the host)

python -m eval.run_eval 5 agent eval/heldout_set.jsonl
python eval/gate.py
python -m pytest -q
```
