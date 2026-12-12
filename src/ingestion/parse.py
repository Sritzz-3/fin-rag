import re
import unicodedata
import fitz  # PyMuPDF
from pathlib import Path

# HDFC's PDF font encodes the rupee sign as K, I or H. Fix it when it
# sits right before an Indian-style number (K26,19,609) or a unit (I Cr).
RUPEE_NUM = re.compile(r"(?<![A-Za-z0-9])[KIH]\s?(?=\d{1,3}(?:,\d{2,3})+)")
RUPEE_UNIT = re.compile(r"(?<![A-Za-z0-9])[KIH](?= ?(?:Cr|crore|lakh|Lakh)\b)")


def clean(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)   # ﬁ -> fi, ﬂ -> fl
    s = RUPEE_NUM.sub("₹", s)
    s = RUPEE_UNIT.sub("₹", s)
    s = re.sub(r"`\s?(?=crore|Cr\b|lakh|Lakh)", "₹", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def _inside(block, bboxes, pad=2):
    x0, y0, x1, y1 = block[:4]
    return any(x0 >= a - pad and y0 >= b - pad and x1 <= c + pad and y1 <= d + pad
               for a, b, c, d in bboxes)


def _good_table(t, md):
    """Keep only real data tables: enough rows/columns and mostly numbers."""
    if t.row_count < 3 or t.col_count < 2:
        return False
    digits = sum(ch.isdigit() for ch in md)
    return len(md) > 150 and digits / len(md) > 0.08


def _clean_table(t):
    md = t.to_markdown().replace("<br>", " ")
    head, _, rest = md.partition("\n")
    head = re.sub(r"Col\d+", "", head)     # remove Col1, Col2 ... header noise
    return clean(head + "\n" + rest)


def _caption(blocks, table_bbox, max_chars=300):
    """Text just above the table: usually the title and the unit."""
    above = [b for b in blocks if b[6] == 0 and b[3] <= table_bbox[1] + 2]
    text = " ".join(clean(b[4]).replace("\n", " ") for b in above[-2:])
    return text[-max_chars:]


def parse_pdf(path: Path):
    """Yield {'type','page','text'} for text blocks and tables, page by page."""
    company, year = path.stem.split("_")
    doc = fitz.open(path)
    for page_no, page in enumerate(doc, start=1):
        blocks = page.get_text("blocks", sort=True)

        kept = []
        for t in page.find_tables().tables:
            md = _clean_table(t)
            if _good_table(t, md):
                kept.append((t, md))

        bboxes = [t.bbox for t, _ in kept]
        for t, md in kept:
            cap = _caption(blocks, t.bbox)
            text = f"Context: {cap}\n{md}" if cap else md
            yield dict(type="table", page=page_no, text=text,
                       company=company, year=year)

        body = "\n".join(clean(b[4]) for b in blocks
                         if b[6] == 0 and not _inside(b, bboxes))
        if body.strip():
            yield dict(type="text", page=page_no, text=body,
                       company=company, year=year)