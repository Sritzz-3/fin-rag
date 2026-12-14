import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from ragas import EvaluationDataset, evaluate
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (Faithfulness, LLMContextPrecisionWithReference,
                           LLMContextRecall, ResponseRelevancy)
from ragas.run_config import RunConfig

args = [a for a in sys.argv[1:] if not a.startswith("--")]
path = args[0]
limit = int(args[1]) if len(args) > 1 else 0   # optional: judge only the first N questions
FAKE = "--fake" in sys.argv                    # dry run without a real model

rows = json.load(open(path))
rows = [r for r in rows
        if r["gold"] != "NOT_FOUND" and "not found in the documents" not in r["answer"].lower()]
if limit:
    rows = rows[:limit]
print(f"Judging {len(rows)} answered questions from {path}", flush=True)

samples = [SingleTurnSample(user_input=r["question"], response=r["answer"],
                            retrieved_contexts=r["contexts"], reference=r["gold"])
           for r in rows]

if FAKE:
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    chat = FakeListChatModel(responses=["{}"])
    emb = DeterministicFakeEmbedding(size=16)
    JUDGE = "fake"
else:
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    chat = ChatOllama(model="qwen2.5:7b", temperature=0, num_ctx=12288, format="json")
    emb = OllamaEmbeddings(model="nomic-embed-text")
    JUDGE = "qwen2.5:7b via Ollama (local)"

result = evaluate(
    EvaluationDataset(samples=samples),
    metrics=[Faithfulness(), ResponseRelevancy(), LLMContextRecall(),
             LLMContextPrecisionWithReference()],
    llm=LangchainLLMWrapper(chat),
    embeddings=LangchainEmbeddingsWrapper(emb),
    run_config=RunConfig(timeout=900, max_workers=1, max_retries=2),
    raise_exceptions=False,
)
df = result.to_pandas()

NAMES = {"faithfulness": "faithfulness",
         "answer_relevancy": "answer_relevancy",
         "context_recall": "context_recall",
         "llm_context_precision_with_reference": "context_precision"}


def clean(v):
    return None if v != v else round(float(v), 3)   # NaN -> None


summary = {}
for col, name in NAMES.items():
    vals = [v for v in (clean(x) for x in df[col].tolist()) if v is not None]
    summary[name] = {"mean": round(sum(vals) / len(vals), 3) if vals else None,
                     "scored": len(vals), "of": len(df)}

per_question = []
for i, r in enumerate(rows):
    item = {"id": r["id"]}
    for col, name in NAMES.items():
        item[name] = clean(df[col].iloc[i])
    per_question.append(item)

out = Path("eval/results") / f"ragas_{Path(path).stem}.json"
out.write_text(json.dumps({"judge": JUDGE, "source": path, "summary": summary,
                           "per_question": per_question}, indent=2))

print(f"\n===== RAGAS ({JUDGE}) =====")
for name, s in summary.items():
    mean = "n/a" if s["mean"] is None else f"{s['mean']:.2f}"
    print(f"{name:18s} {mean}   (scored {s['scored']} of {s['of']})")
print("Saved to", out)