import re
from typing import List, TypedDict

import ollama
from langgraph.graph import END, START, StateGraph

from src.retrieval.dense import _load
from src.retrieval.rerank import rerank_retrieve

LLM = "qwen2.5:7b"

SYSTEM = (
    "You answer questions about company annual reports using ONLY the numbered context chunks. "
    "After every fact, cite the chunk number in square brackets, for example: The ratio was 1.33% [2]. "
    "Never write page numbers or report names yourself. "
    "Copy numbers exactly as written in the chunk. "
    "Each chunk header shows the company and report year; a report also contains "
    "prior-year comparison columns, so read the column headers to pick the right date. "
    "Never mix numbers from different companies. "
    "Use period-end totals for the whole company from the main financial statements or summary tables; do not use average balances or figures for one division, segment or subsidiary unless the question asks for them. "
    "For questions about change over time, give the value for each year with its own citation; give a percentage or difference only if you can work it out from the cited values. "
    "If the context does not contain the answer, reply exactly: Not found in the documents."
)

FY = re.compile(r"(?:\bFY|fiscal(?: year)?)\s?'?(\d{4}|\d{2})\b", re.I)
MARCH = re.compile(r"\bMarch(?: 31,?)?\s+(\d{4})\b", re.I)
BARE = re.compile(r"\b(20\d\d)\b")
ALL_YEARS_HINT = re.compile(
    r"(?:last|past) (?:two|three|2|3) years|over the years|year[- ]on[- ]year|\byoy\b|\btrend\b", re.I)
COMPANIES = {"hdfc": r"\bhdfc\b", "amex": r"\bamex\b|american express"}
OTHER_ENTITIES = re.compile(
    r"\b(icici|sbi|state bank of india|axis bank|kotak|barclays|jpmorgan|jp morgan|"
    r"citibank|citigroup|bank of america|wells fargo|capital one)\b", re.I)
CITE_N = re.compile(r"\[(\d+)\]")
NUM = re.compile(r"\d[\d,]*\.?\d*")
YEAR = re.compile(r"(?:19|20)\d\d")
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATES = re.compile(
    rf"(?:\b(?:{MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s*\d{{4}})?)"
    rf"|(?:\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTHS})(?:,?\s*\d{{4}})?)"
    r"|(?:\bFY\s?'?\d{2,4}\b)|(?:\bQ[1-4]\b)",
    re.I,
)


def strip_dates(text):
    """Remove dates like 'March 31, 2025', 'FY25' and 'Q3' before checking numbers."""
    return DATES.sub(" ", text)


# ---------- helpers ----------
_cy = None


def company_years():
    """Which report years exist per company, e.g. {'hdfc': [2024, 2025, 2026], 'amex': [...]}"""
    global _cy
    if _cy is None:
        _, col = _load()
        metas = col.get(include=["metadatas"])["metadatas"]
        d = {}
        for m in metas:
            d.setdefault(m["company"], set()).add(m["year"])
        _cy = {c: sorted(ys) for c, ys in d.items()}
    return _cy


def detect_companies(q):
    return [c for c, p in COMPANIES.items() if re.search(p, q, re.I)]


def detect_years(q):
    ys = set()
    for m in FY.findall(q):
        y = int(m)
        ys.add(2000 + y if y < 100 else y)
    ys |= {int(m) for m in MARCH.findall(q)}
    ys |= {int(m) for m in BARE.findall(q)}
    return sorted(ys)


def resolve(year, avail):
    """Use that year's report, or the next one (it holds prior-year columns)."""
    if year in avail:
        return year
    if year + 1 in avail:
        return year + 1
    return None


def _numbers(text):
    out = set()
    for n in NUM.findall(text):
        n = n.rstrip(".,").replace(",", "")
        if not n or YEAR.fullmatch(n):
            continue
        if "." not in n and len(n) == 1:
            continue
        out.add(round(float(n), 4))
    return out


def _grounded(value, ctx_vals):
    """A number is OK if it is in the cited text, or is a difference of two such numbers."""
    if value in ctx_vals:
        return True
    vals = list(ctx_vals)[:1500]
    return any(abs(abs(a - b) - value) < 0.0051 for a in vals for b in vals)

def _repair(ans, chunks, question):
    """If the model cited the wrong chunk number but every figure appears in some
    retrieved chunk, re-attach the citations to the chunks that really contain them."""
    nums = _numbers(strip_dates(CITE_N.sub("", ans)))
    q_vals = _numbers(question)
    chunk_vals = [_numbers(c["text"]) for c in chunks]
    use = []
    for v in sorted(nums):
        if v in q_vals:
            continue
        hit = next((i for i, vals in enumerate(chunk_vals, 1) if v in vals), None)
        if hit is None:
            return None            # a figure is in no retrieved chunk: do not repair
        if hit not in use:
            use.append(hit)
    if not use:
        return None
    text = re.sub(r"\s+([.,;])", r"\1", CITE_N.sub("", ans).strip())
    return text + " " + " ".join(f"[{i}]" for i in sorted(use))

# ---------- graph ----------
class State(TypedDict, total=False):
    question: str
    targets: List[dict]
    chunks: List[dict]
    answer: str
    issues: List[str]
    attempts: int
    status: str
    raw_answer: str


def plan_node(state):
    q = state["question"]
    cy = company_years()
    named = detect_companies(q)
    if OTHER_ENTITIES.search(q) and not named:   # asks about a company we have no reports for
        return {"targets": [], "status": "no_data", "attempts": 0, "issues": []}
    companies = [c for c in named if c in cy] or list(cy)
    years = detect_years(q)
    if len(years) >= 2:                          # "FY2023 to FY2025" -> include FY2024 too
        years = list(range(min(years), max(years) + 1))
    targets = []
    for c in companies:
        avail = cy[c]
        if years:
            resolved = sorted({r for r in (resolve(y, avail) for y in years) if r})
            targets += [{"company": c, "year": y} for y in resolved]
        elif ALL_YEARS_HINT.search(q):
            targets += [{"company": c, "year": y} for y in avail]
        else:
            targets.append({"company": c, "year": None})
    if not targets:
        return {"targets": [], "status": "no_data", "attempts": 0, "issues": []}
    return {"targets": targets, "attempts": 0, "issues": []}


def retrieve_node(state):
    q, targets = state["question"], state["targets"]
    per = 5 if len(targets) == 1 else 3 if len(targets) <= 4 else 2
    chunks = []
    for t in targets:
        where = {k: v for k, v in t.items() if v is not None}
        chunks += rerank_retrieve(q, k=per, where=where)
    return {"chunks": chunks}


def generate_node(state):
    chunks = state["chunks"]
    context = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks, 1))
    prompt = f"Context:\n{context}\n\nQuestion: {state['question']}\n"
    if state.get("issues"):
        prompt += ("\nYour previous answer was rejected for these reasons:\n- "
                   + "\n- ".join(state["issues"]) + "\nWrite a corrected answer.\n")
    prompt += "Answer:"
    resp = ollama.chat(
        model=LLM,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": prompt}],
        options={"temperature": 0, "num_ctx": 12288},
    )
    return {"answer": resp["message"]["content"].strip(),
            "attempts": state.get("attempts", 0) + 1}


def verify_node(state):
    ans, chunks, q = state["answer"], state["chunks"], state["question"]
    if "not found in the documents" in ans.lower():
        return {"issues": []}
    issues = []
    cited = {int(x) for x in CITE_N.findall(ans)}
    if not cited:
        issues.append("The answer has no [n] citations.")
    missing = sorted(c for c in cited if not 1 <= c <= len(chunks))
    if missing:
        issues.append(f"Cited chunks {missing} do not exist.")
    good = [c for c in cited if 1 <= c <= len(chunks)]
    if good:
        ctx_vals = _numbers(" ".join(chunks[c - 1]["text"] for c in good)) | _numbers(q)
        bad = sorted(v for v in _numbers(strip_dates(CITE_N.sub("", ans)))
                     if not _grounded(v, ctx_vals))
        if bad:
            fixed = _repair(ans, chunks, q)
            if fixed:
                return {"answer": fixed, "issues": []}
            issues.append(f"These numbers do not appear in the cited chunks: {bad}. "
                          "Use only figures written in the cited chunks.")
    return {"issues": issues}


def finalize_node(state):
    if state.get("status") == "no_data":
        return {"answer": "Not found in the documents (no report covers the company or year asked about)."}
    if state.get("issues"):
        return {"answer": "Not found in the documents (could not produce a verified, cited answer).",
                "status": "unverified", "raw_answer": state["answer"]}
    ans, chunks = state["answer"], state["chunks"]
    if "not found in the documents" in ans.lower():
        return {"status": "refused"}

    def label(m):
        meta = chunks[int(m.group(1)) - 1]["meta"]
        return f"({meta['company'].upper()} FY{meta['year']} p.{meta['page']})"

    return {"answer": CITE_N.sub(label, ans), "status": "ok"}


def _after_plan(state):
    return "finalize" if state.get("status") == "no_data" else "retrieve"


def _after_verify(state):
    return "generate" if state["issues"] and state["attempts"] < 2 else "finalize"


g = StateGraph(State)
g.add_node("plan", plan_node)
g.add_node("retrieve", retrieve_node)
g.add_node("generate", generate_node)
g.add_node("verify", verify_node)
g.add_node("finalize", finalize_node)
g.add_edge(START, "plan")
g.add_conditional_edges("plan", _after_plan, {"retrieve": "retrieve", "finalize": "finalize"})
g.add_edge("retrieve", "generate")
g.add_edge("generate", "verify")
g.add_conditional_edges("verify", _after_verify, {"generate": "generate", "finalize": "finalize"})
g.add_edge("finalize", END)
app = g.compile()


def run_agent(question, return_state=False):
    out = app.invoke({"question": question})
    if return_state:
        return out
    return out["answer"], out.get("chunks", [])


if __name__ == "__main__":
    import sys
    s = run_agent(sys.argv[1], return_state=True)
    print("Searched:", s.get("targets"), "| status:", s.get("status"),
          "| attempts:", s.get("attempts"))
    print("\nANSWER:\n", s["answer"])
    print("\nSOURCES:")
    for i, c in enumerate(s.get("chunks", []), 1):
        m = c["meta"]
        print(f"[{i}] {m['company'].upper()} FY{m['year']} p.{m['page']} ({m['type']})")
    if s.get("issues"):
        print("\nISSUES:", s["issues"])
        print("\nREJECTED ANSWER WAS:\n", s.get("raw_answer"))# test change
