import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "eval" / "results" / "manifest.json"

# Files that decide what the system answers. If one changes, the saved
# evaluation results are out of date and must be generated again.
TRACKED = sorted(
    [p for d in ("src/ingestion", "src/retrieval", "src/agent", "src/rag")
     for p in (ROOT / d).glob("*.py")]
    + [ROOT / "eval" / "gold_set.jsonl", ROOT / "eval" / "heldout_set.jsonl"]
)

# (results file, minimum answer correct, minimum correct refusals, minimum valid citations)
CHECKS = [
    ("eval/results/agent_k5.json", 0.90, 1.00, 0.90),
    ("eval/results/agent_k5_heldout_set.json", 0.70, 1.00, 0.80),
]


def fingerprint():
    h = hashlib.sha256()
    for p in TRACKED:
        h.update(str(p.relative_to(ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def metrics(path):
    rows = json.load(open(ROOT / path))
    answerable = [r for r in rows if r["gold"] != "NOT_FOUND"]
    refusal_qs = [r for r in rows if r["gold"] == "NOT_FOUND"]
    cites = [r["citation_valid"] for r in answerable if r.get("citation_valid") is not None]
    return {
        "correct": sum(r["correct"] for r in answerable) / len(answerable),
        "refusals": sum(r["correct"] for r in refusal_qs) / len(refusal_qs),
        "citations": sum(cites) / len(cites),
    }


def main():
    if "--write" in sys.argv:
        MANIFEST.write_text(json.dumps({
            "fingerprint": fingerprint(),
            "written": datetime.now(timezone.utc).isoformat(),
            "files": [str(p.relative_to(ROOT)) for p in TRACKED],
        }, indent=2))
        print("Manifest written for", len(TRACKED), "files.")
        return 0

    failures = []
    if not MANIFEST.exists():
        failures.append("No manifest.json. Run the evaluation, then: python eval/gate.py --write")
    elif json.loads(MANIFEST.read_text())["fingerprint"] != fingerprint():
        failures.append("Code or question files changed since the last evaluation. "
                        "Re-run the evaluation, then: python eval/gate.py --write")

    for path, min_correct, min_refusals, min_cites in CHECKS:
        if not (ROOT / path).exists():
            failures.append(f"Missing results file: {path}")
            continue
        m = metrics(path)
        print(f"{path}\n  correct {m['correct']:.0%} (min {min_correct:.0%}) | "
              f"refusals {m['refusals']:.0%} (min {min_refusals:.0%}) | "
              f"valid citations {m['citations']:.0%} (min {min_cites:.0%})")
        if m["correct"] < min_correct:
            failures.append(f"{path}: answer correct {m['correct']:.0%} is below {min_correct:.0%}")
        if m["refusals"] < min_refusals:
            failures.append(f"{path}: correct refusals {m['refusals']:.0%} is below {min_refusals:.0%}")
        if m["citations"] < min_cites:
            failures.append(f"{path}: valid citations {m['citations']:.0%} is below {min_cites:.0%}")

    if failures:
        print("\nGATE FAILED:")
        for f in failures:
            print(" -", f)
        return 1
    print("\nGATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())