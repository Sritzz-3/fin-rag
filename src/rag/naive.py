import sys
import ollama
from src.retrieval.dense import retrieve

SYSTEM = (
    "You answer questions about bank annual reports using ONLY the provided context. "
    "Cite the source of each fact using its header, for example (HDFC FY2025 p.204). "
    "If the context does not contain the answer, reply exactly: Not found in the documents."
)


def answer(question, k=5, where=None, model="qwen2.5:7b"):
    chunks = retrieve(question, k, where)
    context = "\n\n".join(c["text"] for c in chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    resp = ollama.chat(
        model=model,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": prompt}],
        options={"temperature": 0, "num_ctx": 8192},
    )
    return resp["message"]["content"], chunks


if __name__ == "__main__":
    ans, chunks = answer(sys.argv[1])
    print("\nANSWER:\n", ans)
    print("\nSOURCES:")
    for c in chunks:
        m = c["meta"]
        print(f"- {m['company'].upper()} FY{m['year']} p.{m['page']} ({m['type']}) dist {c['distance']:.3f}")