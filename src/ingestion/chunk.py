from transformers import AutoTokenizer
from langchain_text_splitters import RecursiveCharacterTextSplitter

MODEL_NAME = "BAAI/bge-m3"
CHUNK_TOKENS = 800
OVERLAP_TOKENS = 100

tok = AutoTokenizer.from_pretrained(MODEL_NAME)

# the splitter now counts tokens (using the embedding model's own tokenizer)
splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    tok, chunk_size=CHUNK_TOKENS, chunk_overlap=OVERLAP_TOKENS)


def ntok(s):
    return len(tok.encode(s, add_special_tokens=False))


def split_table(text, max_tokens=CHUNK_TOKENS):
    """Long tables are cut by rows; the header is repeated in every piece."""
    if ntok(text) <= max_tokens:
        return [text]
    lines = text.split("\n")
    n = 3 if lines[0].startswith("Context:") else 2
    head, body = "\n".join(lines[:n]), lines[n:]
    head_t = ntok(head)
    pieces, cur, cur_t = [], [], 0
    for ln in body:
        t = ntok(ln) + 1
        if cur and head_t + cur_t + t > max_tokens:
            pieces.append(head + "\n" + "\n".join(cur))
            cur, cur_t = [], 0
        cur.append(ln)
        cur_t += t
    if cur:
        pieces.append(head + "\n" + "\n".join(cur))
    return pieces


def make_chunks(records):
    chunks = []
    for rec_no, r in enumerate(records):
        header = f"[{r['company'].upper()} | FY{r['year']} | p.{r['page']} | {r['type']}]\n"
        if r["type"] == "table":
            pieces = split_table(r["text"])
        else:
            pieces = splitter.split_text(r["text"])
        for i, p in enumerate(pieces):
            chunks.append({
                "id": f"{r['company']}_{r['year']}_p{r['page']}_{r['type']}_{rec_no}_{i}",
                "text": header + p,
                "meta": dict(company=r["company"], year=int(r["year"]),
                             page=r["page"], type=r["type"]),
            })
    return chunks