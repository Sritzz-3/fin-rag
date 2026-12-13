import json
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.agent.graph import company_years, run_agent

LOG = Path("logs/queries.jsonl")
CITED = re.compile(r"\(([A-Za-z]+) FY(\d{4}) p\.(\d+)\)")


@asynccontextmanager
async def lifespan(app):
    # load the heavy models once at startup, so the first question is not slow
    from src.retrieval.dense import _load
    from src.retrieval.hybrid import _build
    from src.retrieval.rerank import _load_ce
    _load()
    _build()
    _load_ce()
    company_years()
    yield


app = FastAPI(title="Fin-RAG API", version="1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str


class Source(BaseModel):
    n: int
    company: str
    year: int
    page: int
    type: str
    cited: bool
    snippet: str


class AskResponse(BaseModel):
    answer: str
    status: str
    attempts: int
    seconds: float
    targets: List[dict]
    sources: List[Source]


@app.get("/health")
def health():
    return {"status": "ok", "reports": company_years()}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    q = req.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question is empty")

    t0 = time.time()
    s = run_agent(q, return_state=True)
    seconds = round(time.time() - t0, 1)

    answer = s["answer"]
    cited_keys = {(c.lower(), int(y), int(p)) for c, y, p in CITED.findall(answer)}
    sources = []
    for i, c in enumerate(s.get("chunks", []), 1):
        m = c["meta"]
        sources.append(Source(
            n=i, company=m["company"], year=m["year"], page=m["page"], type=m["type"],
            cited=(m["company"].lower(), m["year"], m["page"]) in cited_keys,
            snippet=c["text"][:700]))

    resp = AskResponse(answer=answer, status=s.get("status", "unknown"),
                       attempts=s.get("attempts", 0), seconds=seconds,
                       targets=s.get("targets", []), sources=sources)

    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "question": q,
                            "status": resp.status, "attempts": resp.attempts,
                            "seconds": seconds, "n_sources": len(sources)}) + "\n")
    return resp