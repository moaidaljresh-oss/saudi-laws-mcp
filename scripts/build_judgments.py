"""Build the judgments index and body shards from the JSON files pulled from the two official portals.

Usage: python scripts/build_judgments.py OUT_DIR FILE.json [FILE.json ...]
  moj_judgments_*.json  - البوابة القانونية، وزارة العدل (laws.moj.gov.sa)
  bog_judgments_*.json  - المدونات القضائية، ديوان المظالم (bog.gov.sa)
Writes OUT_DIR/judgments.db (metadata, excerpts and a contentless FTS5 index) and
OUT_DIR/bodies/NNNN.json.gz (full texts, SHARD judgments per file, fetched on demand).
"""
import json
import os
import re
import sqlite3
import sys
import gzip
import html
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import index_form  # noqa: E402

DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
LEVEL = {"1": "ابتدائي", "2": "استئناف", "3": "عليا"}


def clean(v) -> str:
    v = "" if v is None else str(v)
    if v in ("None", "null"):
        return ""
    if "<" in v and ">" in v:
        v = re.sub(r"<br\s*/?>|</(p|div|li)>", "\n", v, flags=re.I)
        v = re.sub(r"<[^>]+>", "", v)
    return html.unescape(v).replace("\u200b", "").strip()


def idx(*parts) -> str:
    return index_form(" ".join(p for p in parts if p).translate(DIGITS))


SHARD = 200


def excerpt(text: str, n: int = 450) -> str:
    i = text.rfind("نص الحكم")
    part = text[i:] if i >= 0 else text[-n:]
    part = re.sub(r"\s+", " ", part).strip()
    return part[:n] + ("…" if len(part) > n else "")


def moj_row(x):
    level = LEVEL.get(clean(x.get("ct")), "")
    body = {"text": clean(x.get("text")), "facts": clean(x.get("facts")), "reasons": clean(x.get("reasons")),
            "ruling": clean(x.get("ruling")), "appeal_text": clean(x.get("appealText")),
            "appeal_reasons": clean(x.get("appealReasons")), "appeal_ruling": clean(x.get("appealRuling"))}
    if not any(body.values()):
        return None
    meta = dict(src="moj", key=clean(x.get("id")), level=level, court=clean(x.get("court")),
                city=clean(x.get("city")), number=clean(x.get("no")), case_no=clean(x.get("caseNo")),
                date_h=clean(x.get("date")), year=int(clean(x.get("year")) or 0) or None,
                title=clean(x.get("title")), collection="", summary=excerpt(body["appeal_text"] or body["text"]), rules="",
                appeal_no=clean(x.get("appealNo")), appeal_date=clean(x.get("appealDate")),
                appeal_court=clean(x.get("appealCourt")), pdf="")
    text = idx(meta["title"], *body.values())
    return meta, body, text, idx(meta["title"])


def bog_row(x):
    title = re.sub(r"^\d+\s*-\s*", "", clean(x.get("Title")) or clean(x.get("FileLeafRef")))
    title = re.sub(r"\.pdf$", "", title, flags=re.I)
    body = {"facts": clean(x.get("BOG_BlogFacts")), "reasons": clean(x.get("BOG_BlogReasons")),
            "operative": clean(x.get("PrincipleBlogOperative"))}
    date = clean(x.get("BOG_BlogSessionDate"))
    m = re.search(r"(1[34]\d\d)", date) or re.search(r"(1[34]\d\d)", clean(x.get("collection")))
    coll = clean(x.get("collection"))
    meta = dict(src="bog", key=clean(x.get("FileRef")), level="", court="ديوان المظالم",
                city="", number=clean(x.get("Bog_BlogElementaryJudgmentNo")), case_no=clean(x.get("BOG_BlogCaseNo")),
                date_h=date, year=int(m.group(1)) if m else None, title=title, collection=coll,
                summary=clean(x.get("Comments")), rules=clean(x.get("BOG_BlogRulesRegulations")),
                appeal_no=clean(x.get("Bog_BlogAuditJudgmentNo")), appeal_date="", appeal_court="",
                pdf=clean(x.get("FileRef")))
    kind = "إداري" if "الإدارية" in coll and "التجارية" not in coll else ""
    if "التجارية" in coll:
        kind = "تجاري"
    elif "الجزائية" in coll:
        kind = "جزائي"
    meta["level"] = kind
    text = idx(title, meta["summary"], meta["rules"], clean(x.get("KeyWords")), *body.values())
    return meta, body, text, idx(title, meta["summary"])


COLS = ["src", "key", "level", "court", "city", "number", "case_no", "date_h", "year", "title", "collection",
        "summary", "rules", "appeal_no", "appeal_date", "appeal_court", "pdf"]


def write_shard(out, shard, bodies):
    with gzip.open(os.path.join(out, "bodies", f"{shard:04d}.json.gz"), "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(bodies, f, ensure_ascii=False, separators=(",", ":"))


def main(out, files):
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "bodies"))
    dbp = os.path.join(out, "judgments.db")
    db = sqlite3.connect(dbp)
    db.executescript(f"""
        PRAGMA page_size=4096;
        CREATE TABLE judgments (id INTEGER PRIMARY KEY, {', '.join(c + ' TEXT' if c != 'year' else 'year INTEGER' for c in COLS)});
        CREATE VIRTUAL TABLE judgments_fts USING fts5(head, body, content='', columnsize=0, detail=none, tokenize='unicode61');
    """)
    seen, n, bodies = set(), 0, {}
    # BOG first, then MOJ by court level, so ids are stable for a given set of files
    files = sorted(files, key=lambda f: (not os.path.basename(f).startswith("bog"), os.path.basename(f)))
    for f in files:
        rows = json.load(open(f, encoding="utf-8"))
        conv = moj_row if os.path.basename(f).startswith("moj") else bog_row
        for x in rows:
            if x.get("error"):
                continue
            r = conv(x)
            if not r:
                continue
            meta, body, text, head = r
            k = (meta["src"], meta["key"])
            if k in seen:
                continue
            seen.add(k)
            n += 1
            db.execute(f"INSERT INTO judgments (id, {', '.join(COLS)}) VALUES ({', '.join('?' * (len(COLS) + 1))})",
                       [n] + [meta[c] or None for c in COLS])
            db.execute("INSERT INTO judgments_fts(rowid, head, body) VALUES (?, ?, ?)", (n, head, text))
            bodies[str(n)] = {k2: v for k2, v in body.items() if v}
            if n % SHARD == SHARD - 1:
                write_shard(out, n // SHARD, bodies)
                bodies = {}
    if bodies:
        write_shard(out, n // SHARD, bodies)
    db.executescript("""
        CREATE INDEX j_src ON judgments(src, level);
        CREATE INDEX j_num ON judgments(number);
        CREATE INDEX j_case ON judgments(case_no);
        CREATE TABLE info (k TEXT PRIMARY KEY, v TEXT);
        INSERT INTO judgments_fts(judgments_fts) VALUES('optimize');
    """)
    db.execute("INSERT INTO info VALUES ('count', ?), ('shard', ?)", (str(n), str(SHARD)))
    db.commit()
    db.execute("VACUUM")
    db.close()
    print(f"{n} judgments -> {dbp} ({os.path.getsize(dbp) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
