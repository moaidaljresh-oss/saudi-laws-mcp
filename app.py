"""saudi_laws_mcp: a remote MCP server for Saudi laws and regulations, with no dependencies.

Runs as a plain ASGI app (Vercel, or `uvicorn app:app`). Speaks MCP's Streamable HTTP transport in its
stateless JSON form. Data: The Saudi Legal Corpus for AI (Abdullah Almohammedi, MIT licence),
https://github.com/Abdullah-m7/saudi-legal-corpus-ai, pinned to one commit and downloaded on first use.
The texts are an unofficial compilation; the binding text is the one published in Umm Al-Qura.
"""
import inspect
import json
import os
import re
import sqlite3
import threading
import time
import typing
import urllib.request
from typing import Annotated

COMMIT = "7c794ef49336f5280f34f3722f00ed7fc9bea4a4"
BASE = f"https://raw.githubusercontent.com/Abdullah-m7/saudi-legal-corpus-ai/{COMMIT}/data"
FILES = {
    "index.jsonl": "corpus_unified_index/corpus_unified_llm_index.jsonl",
    "registry.json": "corpus_registry/corpus_registry.json",
    "glossary.json": "corpus_glossary/corpus_glossary.json",
}
DATA_DIR = os.environ.get("LAWS_DATA_DIR", "/tmp/saudi_laws")
DB_PATH = os.path.join(DATA_DIR, "laws.db")
SOURCE_NOTE = (
    "المصدر: مدوّنة Saudi Legal Corpus (نص غير رسمي، رخصة MIT). "
    "النص الملزم هو المنشور في جريدة أم القرى وموقع هيئة الخبراء."
)
INSTRUCTIONS = (
    "Search and read Saudi laws, implementing regulations and their statutory definitions, article by article, "
    "in Arabic. Start with saudi_laws_search for a topic or saudi_laws_list_laws to find a law, then "
    "saudi_laws_get_article or saudi_laws_get_law_articles to read the exact text. Quote article text verbatim and "
    "cite the law title and article number. The texts are an unofficial compilation; the binding text is the one "
    "published in Umm Al-Qura, and amendments after the compilation date may be missing. "
    "For an inheritance question (قسمة تركة، مواريث، فرائض), call faraid_calculate with the living heirs only; "
    "present its table as given and keep its closing caution. If an heir died before the estate was divided, "
    "use faraid_munasakhat. For official Saudi statistics (GASTAT), use saudi_stats_search, then "
    "saudi_stats_describe, then saudi_stats_query, and cite the source line it returns. For how Saudi commercial "
    "courts ruled on a dispute or applied an article, use saudi_cases_search then saudi_cases_get; these cases "
    "have no official numbers, so never present the index number as a court case number. "
    "For published judgments with official numbers, including appeal and Supreme Court rulings and the Board of "
    "Grievances (administrative judiciary), use saudi_judgments_search then saudi_judgments_get, and cite the "
    "court, the judgment number and the date it gives, never the id in square brackets."
)


def Field(**kw):
    """Schema metadata for a tool argument (read by _schema)."""
    return kw

# ---- Arabic normalization ----

_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)
_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
STOPWORDS = {
    "في", "من", "على", "علي", "الى", "الي", "عن", "او", "و", "ما", "التي", "الذي", "هل", "كم",
    "مع", "ان", "إن", "أن", "لا", "هو", "هي", "ذلك", "هذا", "هذه", "كل", "اي", "بين", "ماده", "الماده",
}


def normalize(text: str) -> str:
    """Remove diacritics and tatweel and unify letter variants."""
    t = _DIACRITICS.sub("", text or "")
    t = re.sub("[أإآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = _NON_WORD.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def stem(token: str) -> str:
    """Light stemming: strip a leading definite article and its attached particles."""
    for p in _PREFIXES:
        if token.startswith(p) and len(token) - len(p) >= 2:
            return token[len(p):]
    return token


def index_form(text: str) -> str:
    return " ".join(stem(w) for w in normalize(text).split())


def query_tokens(query: str) -> list[str]:
    toks = [stem(w) for w in normalize(query).split()]
    return [t for t in toks if t and t not in STOPWORDS and len(t) > 1]

# ---- Index builder ----


def main(index_path: str, registry_path: str, glossary_path: str, out: str) -> None:
    recs = [json.loads(line) for line in open(index_path, encoding="utf-8") if line.strip()]
    registry = json.load(open(registry_path, encoding="utf-8"))
    glossary = json.load(open(glossary_path, encoding="utf-8"))

    tracks = {t.get("display_name_ar"): t for t in registry["tracks"]}

    db = sqlite3.connect(out)
    db.executescript(
        """
        DROP TABLE IF EXISTS laws; DROP TABLE IF EXISTS articles; DROP TABLE IF EXISTS articles_fts;
        DROP TABLE IF EXISTS terms;
        CREATE TABLE laws (doc_id TEXT PRIMARY KEY, title TEXT, title_norm TEXT, law_id TEXT,
            component TEXT, article_count INTEGER, first_article INTEGER, last_article INTEGER,
            notes TEXT, source_authority TEXT, text_status TEXT, display_name_en TEXT, track_id TEXT);
        CREATE TABLE articles (rowid INTEGER PRIMARY KEY, doc_id TEXT, seq INTEGER, article_number INTEGER,
            heading TEXT, text TEXT, text_status TEXT, record_id TEXT);
        CREATE INDEX idx_art ON articles(doc_id, article_number);
        CREATE INDEX idx_seq ON articles(doc_id, seq);
        CREATE VIRTUAL TABLE articles_fts USING fts5(title, body, content='', tokenize='unicode61');
        CREATE TABLE terms (term TEXT, term_norm TEXT, definition TEXT, doc_title TEXT, article_number INTEGER,
            record_id TEXT);
        """
    )

    doc_ids: dict[str, str] = {}
    seq: dict[str, int] = {}
    for r in recs:
        title = r["law_title_ar"]
        if title not in doc_ids:
            doc_ids[title] = f"L{len(doc_ids) + 1:03d}"
        d = doc_ids[title]
        seq[d] = seq.get(d, 0) + 1
        cur = db.execute(
            "INSERT INTO articles (doc_id, seq, article_number, heading, text, text_status, record_id) VALUES (?,?,?,?,?,?,?)",
            (d, seq[d], r["article_number"], r.get("llm_title_ar"), r["text_ar"], r.get("text_status"), r["record_id"]),
        )
        db.execute(
            "INSERT INTO articles_fts (rowid, title, body) VALUES (?,?,?)",
            (cur.lastrowid, index_form(title), index_form(r["text_ar"])),
        )

    for title, d in doc_ids.items():
        rows = [r for r in recs if r["law_title_ar"] == title]
        nums = [r["article_number"] for r in rows]
        t = tracks.get(title, {})
        db.execute(
            "INSERT INTO laws VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (d, title, normalize(title), rows[0]["law_id"], rows[0]["law_component"], len(rows), min(nums), max(nums),
             t.get("notes"), t.get("source_authority"), t.get("official_text_status"), t.get("display_name_en"),
             t.get("track_id")),
        )

    track_titles = {t["track_id"]: t.get("display_name_ar") for t in registry["tracks"]}
    for term, defs in glossary["terms"].items():
        for df in defs:
            db.execute(
                "INSERT INTO terms VALUES (?,?,?,?,?,?)",
                (df.get("term_as_written") or term, normalize(term), df["definition_text"],
                 track_titles.get(df.get("track_id"), df.get("track_id")), df.get("article_number"),
                 df.get("source_record_id")),
            )
    db.commit()
    db.execute("INSERT INTO articles_fts(articles_fts) VALUES('optimize')")
    db.commit()
    print(f"laws={len(doc_ids)} articles={len(recs)} terms={db.execute('select count(*) from terms').fetchone()[0]}")




_db = None
_lock = threading.Lock()


def _ensure_db() -> sqlite3.Connection:
    global _db
    with _lock:
        if _db is None:
            if not os.path.exists(DB_PATH):
                os.makedirs(DATA_DIR, exist_ok=True)
                paths = []
                for name, rel in FILES.items():
                    dest = os.path.join(DATA_DIR, name)
                    if not os.path.exists(dest):
                        urllib.request.urlretrieve(f"{BASE}/{rel}", dest + ".part")
                        os.replace(dest + ".part", dest)
                    paths.append(dest)
                main(*paths, DB_PATH + ".part")
                os.replace(DB_PATH + ".part", DB_PATH)
            _db = sqlite3.connect(DB_PATH, check_same_thread=False)
            _db.row_factory = sqlite3.Row
    return _db


def _q(sql: str, args: tuple = ()) -> list:
    return _ensure_db().execute(sql, args).fetchall()

# ---- Tools ----
def _resolve_law(law: str) -> tuple[sqlite3.Row | None, list[sqlite3.Row]]:
    """Return (law, candidates). law is set when one law matches."""
    law = (law or "").strip()
    if law.upper().startswith("L") and law[1:].isdigit():
        rows = _q("SELECT * FROM laws WHERE doc_id = ?", (law.upper(),))
        return (rows[0], rows) if rows else (None, [])
    n = normalize(law)
    exact = _q("SELECT * FROM laws WHERE title_norm = ?", (n,))
    if exact:
        return exact[0], exact
    words = [w for w in n.split() if len(w) > 1]
    rows = _q("SELECT * FROM laws ORDER BY doc_id")
    cands = [r for r in rows if all(w in r["title_norm"] for w in words)] if words else []
    if len(cands) == 1:
        return cands[0], cands
    if len(cands) > 1 and "لاي" not in n:
        main = [r for r in cands if r["title_norm"].startswith("نظام")]
        if len(main) == 1:
            return main[0], cands
        shortest = min(cands, key=lambda r: len(r["title_norm"]))
        if shortest["title_norm"] == "نظام " + " ".join(words) or shortest["title_norm"].endswith(n):
            return shortest, cands
    return None, cands


def _law_not_found(law: str, cands: list[sqlite3.Row]) -> str:
    if cands:
        lines = "\n".join(f"- {c['doc_id']}: {c['title']}" for c in cands[:15])
        return f"العبارة «{law}» تطابق أكثر من نظام. أعد الطلب بمعرّف واحد منها:\n{lines}"
    return f"لم أجد نظامًا يطابق «{law}». جرّب saudi_laws_list_laws بكلمة من اسمه."


def _fmt_article(r: sqlite3.Row, title: str) -> str:
    return (
        f"### {title} — المادة {r['article_number']}\n"
        f"{r['text']}\n"
        f"_(المعرّف: {r['record_id']} · حالة التحقق: {r['text_status']})_"
    )


def saudi_laws_list_laws(
    query: Annotated[str, Field(description="Words from the law's Arabic title, e.g. 'العمل' or 'الشركات'. Empty lists all.")] = "",
    limit: Annotated[int, Field(ge=1, le=100, description="Rows per page")] = 50,
    offset: Annotated[int, Field(ge=0, description="Rows to skip, for paging")] = 0,
) -> str:
    """List the laws and regulations in the corpus (288 instruments), with each one's id (L###) and article count."""
    words = [w for w in normalize(query).split() if len(w) > 1]
    rows = [r for r in _q("SELECT * FROM laws ORDER BY doc_id") if all(w in r["title_norm"] for w in words)]
    page = rows[offset: offset + limit]
    if not page:
        return f"لا توجد أنظمة تطابق «{query}»." if query else "لا توجد نتائج في هذه الصفحة."
    lines = [f"- {r['doc_id']}: {r['title']} ({r['article_count']} مادة)" for r in page]
    more = f"\n\nالمزيد: offset={offset + limit}" if offset + limit < len(rows) else ""
    return f"عدد المطابق: {len(rows)}\n" + "\n".join(lines) + more


def saudi_laws_search(
    query: Annotated[str, Field(description="Arabic words to find in article text, e.g. 'مكافأة نهاية الخدمة'")],
    law: Annotated[str | None, Field(description="Optional: limit to one law, by id (L###) or Arabic title")] = None,
    limit: Annotated[int, Field(ge=1, le=30, description="Results per page")] = 10,
    offset: Annotated[int, Field(ge=0, description="Results to skip, for paging")] = 0,
) -> str:
    """Full-text search across all articles of Saudi laws and regulations, ranked by relevance.

    Diacritics, hamza forms and the definite article are ignored. Returns each hit's law, article number and an excerpt;
    read the full article with saudi_laws_get_article.
    """
    toks = query_tokens(query)
    if not toks:
        return "اكتب كلمات بحث عربية أكثر تحديدًا."
    doc_filter, args_filter = "", ()
    if law:
        found, cands = _resolve_law(law)
        if not found:
            return _law_not_found(law, cands)
        doc_filter, args_filter = " AND a.doc_id = ?", (found["doc_id"],)

    def run(match: str) -> list[sqlite3.Row]:
        return _q(
            "SELECT a.*, l.title AS law_title, bm25(articles_fts, 2.0, 1.0) AS score "
            "FROM articles_fts JOIN articles a ON a.rowid = articles_fts.rowid JOIN laws l ON l.doc_id = a.doc_id "
            f"WHERE articles_fts MATCH ?{doc_filter} ORDER BY score LIMIT ? OFFSET ?",
            (match, *args_filter, limit, offset),
        )

    rows = run(" AND ".join(f'"{t}"*' for t in toks))
    mode = "كل الكلمات"
    if not rows and len(toks) > 1:
        rows = run(" OR ".join(f'"{t}"*' for t in toks))
        mode = "بعض الكلمات"
    if not rows:
        return f"لا نتائج لـ«{query}». جرّب كلمات أقل أو مرادفًا."
    out = [f"النتائج ({mode}):"]
    for r in rows:
        text = r["text"]
        excerpt = text if len(text) <= 350 else text[:350] + "…"
        out.append(f"- **{r['law_title']}** ({r['doc_id']}) — المادة {r['article_number']}\n  {excerpt}")
    out.append(f"\nالمزيد: offset={offset + limit}")
    return "\n".join(out)


def saudi_laws_get_article(
    law: Annotated[str, Field(description="Law id (L###) or Arabic title, e.g. 'نظام العمل'")],
    article_number: Annotated[int, Field(ge=1, description="Article number, e.g. 84")],
) -> str:
    """Return the full Arabic text of one article, with its verification status and source note."""
    found, cands = _resolve_law(law)
    if not found:
        return _law_not_found(law, cands)
    rows = _q("SELECT * FROM articles WHERE doc_id = ? AND article_number = ? ORDER BY seq", (found["doc_id"], article_number))
    if not rows:
        return (f"لا توجد المادة {article_number} في «{found['title']}» (مواده من {found['first_article']} "
                f"إلى {found['last_article']}).")
    body = "\n\n".join(_fmt_article(r, found["title"]) for r in rows)
    return f"{body}\n\n{SOURCE_NOTE}"


def saudi_laws_get_law_articles(
    law: Annotated[str, Field(description="Law id (L###) or Arabic title")],
    from_article: Annotated[int, Field(ge=1, description="First article number to return")] = 1,
    count: Annotated[int, Field(ge=1, le=40, description="How many articles to return")] = 15,
) -> str:
    """Read a law's articles in order, with the law's details (verification notes, issuing source) on the first page."""
    found, cands = _resolve_law(law)
    if not found:
        return _law_not_found(law, cands)
    rows = _q(
        "SELECT * FROM articles WHERE doc_id = ? AND article_number >= ? ORDER BY article_number, seq LIMIT ?",
        (found["doc_id"], from_article, count),
    )
    head = [f"## {found['title']} ({found['doc_id']}) — {found['article_count']} مادة"]
    if from_article <= found["first_article"]:
        for label, key in (("الجهة والمصدر", "source_authority"), ("حالة النص", "text_status"), ("ملاحظات", "notes")):
            if found[key]:
                head.append(f"**{label}:** {found[key]}")
    body = "\n\n".join(_fmt_article(r, found["title"]) for r in rows) or "لا مواد في هذا النطاق."
    nxt = rows[-1]["article_number"] + 1 if rows else None
    more = f"\n\nالتالي: from_article={nxt}" if nxt and nxt <= found["last_article"] else ""
    return "\n".join(head) + "\n\n" + body + more + f"\n\n{SOURCE_NOTE}"


def saudi_laws_define(
    term: Annotated[str, Field(description="Arabic term, e.g. 'العامل' or 'الشركة القابضة'")],
    limit: Annotated[int, Field(ge=1, le=30, description="Most definitions to return")] = 10,
) -> str:
    """Find how Saudi laws define a term, from their definitions articles (3,318 definitions).

    Extraction is automatic and may miss some definitions; check the article with saudi_laws_get_article.
    """
    n = normalize(term)
    if not n:
        return "اكتب المصطلح."
    rows = _q(
        "SELECT * FROM terms WHERE term_norm = ? OR term_norm = ? UNION ALL "
        "SELECT * FROM terms WHERE term_norm LIKE ? AND term_norm NOT IN (?, ?) LIMIT ?",
        (n, "ال" + n, f"%{n}%", n, "ال" + n, limit),
    )
    if not rows:
        return f"لم أجد تعريفًا لـ«{term}». جرّب saudi_laws_search."
    out = [f"- **{r['term']}** — {r['doc_title']}، المادة {r['article_number']}:\n  {r['definition']}" for r in rows[:limit]]
    return "\n".join(out) + f"\n\n{SOURCE_NOTE}"



# ---- Inheritance (الفرائض) calculator: Hanbali madhhab, as applied in Saudi courts ----
from fractions import Fraction as _F
from itertools import count as _count
from math import lcm as _lcm

_HEIRS = {
    "husband": ("الزوج", "m"), "wives": ("الزوجة", "f"),
    "father": ("الأب", "m"), "mother": ("الأم", "f"), "grandfather": ("الجد (أبو الأب)", "m"),
    "paternal_grandmother": ("الجدة أم الأب", "f"), "maternal_grandmother": ("الجدة أم الأم", "f"),
    "sons": ("الابن", "m"), "daughters": ("البنت", "f"),
    "sons_sons": ("ابن الابن", "m"), "sons_daughters": ("بنت الابن", "f"),
    "great_grandsons": ("ابن ابن الابن", "m"), "great_granddaughters": ("بنت ابن الابن", "f"),
    "gg_grandsons": ("ابن ابن ابن الابن", "m"), "gg_granddaughters": ("بنت ابن ابن الابن", "f"),
    "full_brothers": ("الأخ الشقيق", "m"), "full_sisters": ("الأخت الشقيقة", "f"),
    "paternal_brothers": ("الأخ لأب", "m"), "paternal_sisters": ("الأخت لأب", "f"),
    "maternal_brothers": ("الأخ لأم", "m"), "maternal_sisters": ("الأخت لأم", "f"),
    "full_nephews": ("ابن الأخ الشقيق", "m"), "paternal_nephews": ("ابن الأخ لأب", "m"),
    "full_uncles": ("العم الشقيق", "m"), "paternal_uncles": ("العم لأب", "m"),
    "full_cousins": ("ابن العم الشقيق", "m"), "paternal_cousins": ("ابن العم لأب", "m"),
}
_LEVELS = [("sons", "daughters"), ("sons_sons", "sons_daughters"), ("great_grandsons", "great_granddaughters"),
           ("gg_grandsons", "gg_granddaughters")]
_SPOUSES = ("husband", "wives")

# ذوو الأرحام (first degree from the heir they are placed in the position of)
_ARHAM = {
    "daughter_son": ("ابن البنت", "daughters"), "daughter_daughter": ("بنت البنت", "daughters"),
    "sons_daughter_son": ("ابن بنت الابن", "sons_daughters"), "sons_daughter_daughter": ("بنت بنت الابن", "sons_daughters"),
    "full_sister_son": ("ابن الأخت الشقيقة", "full_sisters"), "full_sister_daughter": ("بنت الأخت الشقيقة", "full_sisters"),
    "paternal_sister_son": ("ابن الأخت لأب", "paternal_sisters"), "paternal_sister_daughter": ("بنت الأخت لأب", "paternal_sisters"),
    "maternal_sibling_son": ("ابن الأخ أو الأخت لأم", "maternal_brothers"),
    "maternal_sibling_daughter": ("بنت الأخ أو الأخت لأم", "maternal_brothers"),
    "full_brother_daughter": ("بنت الأخ الشقيق", "full_brothers"), "paternal_brother_daughter": ("بنت الأخ لأب", "paternal_brothers"),
    "full_nephew_daughter": ("بنت ابن الأخ الشقيق", "full_nephews"), "paternal_nephew_daughter": ("بنت ابن الأخ لأب", "paternal_nephews"),
    "full_uncle_daughter": ("بنت العم الشقيق", "full_uncles"), "paternal_uncle_daughter": ("بنت العم لأب", "paternal_uncles"),
    "full_cousin_daughter": ("بنت ابن العم الشقيق", "full_cousins"), "paternal_cousin_daughter": ("بنت ابن العم لأب", "paternal_cousins"),
    "mothers_father": ("أبو الأم", "mother"),
    "khal_full": ("الخال الشقيق", "mother"), "khal_paternal": ("الخال لأب", "mother"), "khal_maternal": ("الخال لأم", "mother"),
    "khala_full": ("الخالة الشقيقة", "mother"), "khala_paternal": ("الخالة لأب", "mother"), "khala_maternal": ("الخالة لأم", "mother"),
    "amma_full": ("العمة الشقيقة", "father"), "amma_paternal": ("العمة لأب", "father"), "amma_maternal": ("العمة لأم", "father"),
    "amm_maternal": ("العم لأم", "father"),
}
# how the mother's / father's relatives inherit from her / him (they take her / his share as if she / he died)
_MOTHER_SIDE = {"mothers_father": "father", "khal_full": "full_brothers", "khala_full": "full_sisters",
                "khal_paternal": "paternal_brothers", "khala_paternal": "paternal_sisters",
                "khal_maternal": "maternal_brothers", "khala_maternal": "maternal_sisters"}
_FATHER_SIDE = {"amma_full": "full_sisters", "amma_paternal": "paternal_sisters", "amma_maternal": "maternal_sisters",
                "amm_maternal": "maternal_brothers"}
_SIDE_OPTIONS = {"child": ("sons", "daughters"), "son_child": ("sons_sons", "sons_daughters"),
                 "full_sibling": ("full_brothers", "full_sisters"),
                 "paternal_sibling": ("paternal_brothers", "paternal_sisters"),
                 "maternal_sibling": ("maternal_brothers", "maternal_sisters")}


def _distribute(R, members, c):
    units = sum(c[k] * w for k, w in members if c[k])
    return {k: R * c[k] * w / units for k, w in members if c[k]} if units else {}


def faraid_solve(c_in: dict) -> dict:
    c = {k: int(c_in.get(k, 0) or 0) for k in _HEIRS}
    fard, why, blocked = {}, {}, {}

    def block(k, reason):
        if c[k]:
            blocked[k] = reason
            c[k] = 0

    # --- descendants, any depth (الفروع) ---
    Lm = next((i for i, (m, _) in enumerate(_LEVELS) if c[m]), None)
    desc_group = []
    if Lm is not None:
        top_m = _HEIRS[_LEVELS[Lm][0]][0]
        for m, f in _LEVELS[Lm + 1:]:
            block(m, f"محجوب ب{top_m}")
            block(f, f"محجوبة ب{top_m}")
        desc_group = [(_LEVELS[Lm][0], 2), (_LEVELS[Lm][1], 1)]
    taken = _F(0)
    for i in range(Lm if Lm is not None else len(_LEVELS)):
        f = _LEVELS[i][1]
        if not c[f]:
            continue
        if taken == 0:
            fard[f] = _F(1, 2) if c[f] == 1 else _F(2, 3)
            why[f] = "النصف لانفرادها وعدم المعصّب" if c[f] == 1 else "الثلثان لتعددهن وعدم المعصّب"
            taken = fard[f]
        elif taken == _F(1, 2):
            fard[f] = _F(1, 6)
            why[f] = "السدس تكملة الثلثين"
            taken = _F(2, 3)
        elif Lm is not None:
            desc_group.append((f, 1))
            why[f] = f"عصّبها {top_m} النازل عنها (القريب المبارك)، للذكر مثل حظ الأنثيين"
        else:
            block(f, "محجوبة باستكمال من فوقها الثلثين، ولا معصّب لها")
    MD = Lm is not None
    FD = any(c[f] for _, f in _LEVELS)
    D = MD or FD

    siblings = sum(c[k] for k in ("full_brothers", "full_sisters", "paternal_brothers", "paternal_sisters",
                                  "maternal_brothers", "maternal_sisters"))
    spouse = "husband" if c["husband"] else ("wives" if c["wives"] else None)
    if c["father"]:
        block("grandfather", "محجوب بالأب")
    if c["mother"]:
        block("paternal_grandmother", "محجوبة بالأم")
        block("maternal_grandmother", "محجوبة بالأم")
    for k in ("maternal_brothers", "maternal_sisters"):
        if D:
            block(k, "محجوب بالفرع الوارث")
        elif c["father"]:
            block(k, "محجوب بالأب")
        elif c["grandfather"]:
            block(k, "محجوب بالجد")
    for k in ("full_brothers", "full_sisters", "paternal_brothers", "paternal_sisters"):
        if MD:
            block(k, "محجوب بالفرع الوارث الذكر")
        elif c["father"]:
            block(k, "محجوب بالأب")
    jadd_siblings = bool(c["grandfather"]) and (c["full_brothers"] + c["full_sisters"] + c["paternal_brothers"]
                                                + c["paternal_sisters"]) > 0

    if c["husband"]:
        fard["husband"] = _F(1, 4) if D else _F(1, 2)
        why["husband"] = "الربع لوجود الفرع الوارث" if D else "النصف لعدم الفرع الوارث"
    if c["wives"]:
        fard["wives"] = _F(1, 8) if D else _F(1, 4)
        why["wives"] = ("الثمن لوجود الفرع الوارث" if D else "الربع لعدم الفرع الوارث") + (
            "، يشتركن فيه" if c["wives"] > 1 else "")
    umariyya = bool(c["mother"] and c["father"] and spouse and not D and siblings < 2)
    if c["mother"]:
        if D or siblings >= 2:
            fard["mother"] = _F(1, 6)
            why["mother"] = "السدس لوجود الفرع الوارث" if D else "السدس لوجود جمع من الإخوة"
        elif umariyya:
            fard["mother"] = (1 - fard[spouse]) / 3
            why["mother"] = "ثلث الباقي بعد فرض الزوجية (العُمَرية)"
        else:
            fard["mother"] = _F(1, 3)
            why["mother"] = "الثلث لعدم الفرع الوارث وعدم الجمع من الإخوة"
    gms = [k for k in ("paternal_grandmother", "maternal_grandmother") if c[k]]
    for k in gms:
        fard[k] = _F(1, 6) / len(gms)
        why[k] = "السدس" + (" تشترك فيه الجدتان" if len(gms) == 2 else "")
    for parent in ("father", "grandfather"):
        if c[parent] and MD:
            fard[parent] = _F(1, 6)
            why[parent] = "السدس فرضًا لوجود الفرع الوارث الذكر"
        elif c[parent] and FD and not jadd_siblings:
            fard[parent] = _F(1, 6)
            why[parent] = "السدس فرضًا لوجود الفرع الوارث الأنثى"
    mat = c["maternal_brothers"] + c["maternal_sisters"]
    if mat:
        total = _F(1, 6) if mat == 1 else _F(1, 3)
        for k in ("maternal_brothers", "maternal_sisters"):
            if c[k]:
                fard[k] = total * c[k] / mat
                why[k] = "السدس لانفراده" if mat == 1 else "الثلث يشتركون فيه بالسوية ذكرهم كأنثاهم"

    shares, note, special = {}, [], None
    if jadd_siblings:
        # --- grandfather with siblings (مذهب زيد، وهو المذهب عند الحنابلة) ---
        for k in ("full_nephews", "paternal_nephews", "full_uncles", "paternal_uncles", "full_cousins",
                  "paternal_cousins"):
            block(k, "محجوب بالجد")
        fb, fs, pb, ps = (c[k] for k in ("full_brothers", "full_sisters", "paternal_brothers", "paternal_sisters"))
        fixed = _F(sum(fard.values()))
        R = 1 - fixed
        akdariyya = (c["husband"] and c["mother"] and not D and fb + pb == 0 and fs + ps == 1
                     and set(fard) == {"husband", "mother"})
        if akdariyya:
            sis = "full_sisters" if fs else "paternal_sisters"
            shares = {"husband": _F(9, 27), "mother": _F(6, 27), "grandfather": _F(8, 27), sis: _F(4, 27)}
            why["grandfather"] = ("الأكدرية: يُفرض له السدس ولها النصف وتعول إلى تسعة، ثم يُقسم نصيبهما بينهما "
                                  "للذكر مثل حظ الأنثيين")
            why[sis] = why["grandfather"]
            special = "الأكدرية"
        else:
            units = 2 + 2 * (fb + pb) + fs + ps
            options = {"المقاسمة": R * 2 / units}
            if fixed:
                options["ثلث الباقي"] = R / 3
                options["سدس جميع المال"] = _F(1, 6)
            else:
                options["ثلث جميع المال"] = _F(1, 3)
            best = max(options, key=lambda k: options[k])
            g = options[best]
            if R <= _F(1, 6) and fixed:
                g, best = _F(1, 6), "سدس جميع المال"
            shares.update(fard)
            shares["grandfather"] = g
            why["grandfather"] = f"الأحظ له مع الإخوة: {best}"
            S = max(R - g, _F(0))
            if S == 0:
                for k in ("full_brothers", "full_sisters", "paternal_brothers", "paternal_sisters"):
                    block(k, "سقط لاستغراق الفروض مع سدس الجد")
            elif fb + fs and pb + ps:  # المعادّة
                if fb:
                    shares.update(_distribute(S, [("full_brothers", 2), ("full_sisters", 1)], c))
                    for k in ("full_brothers", "full_sisters"):
                        if c[k]:
                            why[k] = "تعصيبًا بعد نصيب الجد (عادّوا الجدَّ بالإخوة لأب)"
                    for k in ("paternal_brothers", "paternal_sisters"):
                        block(k, "عُدّ على الجد في المقاسمة ثم حُجب بالأخ الشقيق (المعادّة)")
                else:
                    cap = _F(1, 2) if fs == 1 else _F(2, 3)
                    take = min(S, cap)
                    shares["full_sisters"] = take
                    why["full_sisters"] = "تأخذ تمام فرضها بعد نصيب الجد (المعادّة)"
                    rest = S - take
                    if rest > 0:
                        shares.update(_distribute(rest, [("paternal_brothers", 2), ("paternal_sisters", 1)], c))
                        for k in ("paternal_brothers", "paternal_sisters"):
                            if c[k]:
                                why[k] = "ما فضل عن فرض الشقيقة (المعادّة)"
                    else:
                        for k in ("paternal_brothers", "paternal_sisters"):
                            block(k, "عُدّ على الجد ثم لم يبقَ له شيء بعد فرض الشقيقة (المعادّة)")
            else:
                mem = [("full_brothers", 2), ("full_sisters", 1), ("paternal_brothers", 2), ("paternal_sisters", 1)]
                shares.update(_distribute(S, mem, c))
                for k, _ in mem:
                    if c[k]:
                        why[k] = "يقاسمون الجد ما بقي للذكر مثل حظ الأنثيين"
            special = "الجد والإخوة"
            if sum(shares.values()) > 1:
                tot = sum(shares.values())
                shares = {k: v / tot for k, v in shares.items()}
    else:
        groups = [
            (desc_group, "تعصيبًا: للذكر مثل حظ الأنثيين"),
            ([("father", 1)], "الباقي تعصيبًا"),
            ([("grandfather", 1)], "الباقي تعصيبًا"),
            ([("full_brothers", 2), ("full_sisters", 1)], "تعصيبًا: للذكر مثل حظ الأنثيين"),
            ([("paternal_brothers", 2), ("paternal_sisters", 1)], "تعصيبًا: للذكر مثل حظ الأنثيين"),
            ([("full_nephews", 1)], "الباقي تعصيبًا"), ([("paternal_nephews", 1)], "الباقي تعصيبًا"),
            ([("full_uncles", 1)], "الباقي تعصيبًا"), ([("paternal_uncles", 1)], "الباقي تعصيبًا"),
            ([("full_cousins", 1)], "الباقي تعصيبًا"), ([("paternal_cousins", 1)], "الباقي تعصيبًا"),
        ]
        if FD and not c["full_brothers"] and c["full_sisters"]:
            groups[3] = ([("full_sisters", 1)], "عصبة مع الغير (مع البنات)")
        elif FD and not c["full_sisters"] and not c["paternal_brothers"] and c["paternal_sisters"]:
            groups[4] = ([("paternal_sisters", 1)], "عصبة مع الغير (مع البنات)")
        if not FD and not c["full_brothers"] and c["full_sisters"]:
            fard["full_sisters"] = _F(1, 2) if c["full_sisters"] == 1 else _F(2, 3)
            why["full_sisters"] = "النصف لانفرادها وعدم المعصّب" if c["full_sisters"] == 1 else "الثلثان لتعددهن وعدم المعصّب"
        if not FD and not c["paternal_brothers"] and c["paternal_sisters"] and not c["full_brothers"]:
            if c["full_sisters"] == 0:
                fard["paternal_sisters"] = _F(1, 2) if c["paternal_sisters"] == 1 else _F(2, 3)
                why["paternal_sisters"] = "النصف لانفرادها" if c["paternal_sisters"] == 1 else "الثلثان لتعددهن"
            elif c["full_sisters"] == 1:
                fard["paternal_sisters"] = _F(1, 6)
                why["paternal_sisters"] = "السدس تكملة الثلثين مع الشقيقة"
            else:
                block("paternal_sisters", "محجوبة باستكمال الشقيقات الثلثين، ولا معصّب لها")
        R = _F(1) - sum(fard.values())

        def asaba(k):
            if k in ("father", "grandfather"):
                return bool(c[k]) and not MD
            return bool(c[k]) and k not in fard

        winner = None
        for gi, (mem, reason) in enumerate(groups):
            if not any(asaba(k) for k, _ in mem):
                continue
            if winner is None:
                winner = gi
                for k, _ in mem:
                    if asaba(k):
                        if k in fard:
                            why[k] += "، والباقي تعصيبًا"
                        elif k not in why:
                            why[k] = reason
            else:
                first = next(k for k, _ in groups[winner][0] if asaba(k))
                name = _HEIRS[first][0]
                for k, _ in mem:
                    if asaba(k):
                        block(k, f"محجوب ب{name}" if _HEIRS[k][1] == "m" else f"محجوبة ب{name}")
        shares = dict(fard)
        if R < 0:
            tot = sum(fard.values())
            shares = {k: v / tot for k, v in fard.items()}
            if winner is not None:
                for k, _ in groups[winner][0]:
                    if asaba(k) and k not in fard:
                        block(k, "سقط لاستغراق الفروض التركة")
            special = "العول"
        elif winner is not None:
            mem = [(k, w) for k, w in groups[winner][0] if asaba(k)]
            if R == 0:
                for k, _ in mem:
                    if k not in fard:
                        block(k, "سقط لاستغراق الفروض التركة")
            else:
                for k, v in _distribute(R, mem, c).items():
                    shares[k] = shares.get(k, 0) + v
        elif R > 0:
            others = {k: v for k, v in fard.items() if k not in _SPOUSES}
            if others:
                rest = 1 - sum(v for k, v in fard.items() if k in _SPOUSES)
                tot = sum(others.values())
                for k, v in others.items():
                    shares[k] = rest * v / tot
                special = "الرد"
        if umariyya:
            special = "العُمَرية"
    shares = {k: v for k, v in shares.items() if v > 0 and c[k]}
    per_head = {k: v / c[k] for k, v in shares.items()}
    awl = None
    if special in (None, "العول", "العُمَرية") and fard:
        asl = _lcm(*[v.denominator for v in fard.values()])
        total = sum(v * asl for v in fard.values())
        if total > asl:
            awl = (asl, int(total))
    base = _lcm(*[v.denominator for v in per_head.values()]) if per_head else 1
    if awl:
        base = _lcm(base, awl[1])
    elif special in (None, "العُمَرية") and fard:
        base = _lcm(base, _lcm(*[v.denominator for v in fard.values()]))
    leftover = 1 - sum(shares.values())
    return {"counts": c, "shares": shares, "per_head": per_head, "why": why, "blocked": blocked,
            "base": base, "awl": awl, "special": special, "note": note, "leftover": leftover}


def _equalize(r, pairs):
    """ذكرهم كأنثاهم: re-split a brother/sister residuary pair equally per head."""
    sh, c = dict(r["shares"]), r["counts"]
    for m, f in pairs:
        if sh.get(m) and sh.get(f) and f not in ("maternal_sisters",):
            tot, n = sh[m] + sh[f], c[m] + c[f]
            sh[m], sh[f] = tot * c[m] / n, tot * c[f] / n
    return sh


def faraid_arham(arham: dict, spouse_key: str | None) -> tuple[list, list]:
    """Hanbali tanzil. Returns (rows, notes); each row: (label, count, why, share of the whole estate)."""
    entries, notes = [], []
    for raw, n in arham.items():
        n = int(n or 0)
        if n <= 0:
            continue
        key, _, tag = str(raw).partition("@")
        key = key.strip()
        if key not in _ARHAM:
            raise ValueError(f"صنف غير معروف في ذوي الأرحام: {key}")
        entries.append((key, tag.strip() or "1", n))
    if not entries:
        return [], []
    spouse_share = {"husband": _F(1, 2), "wives": _F(1, 4)}.get(spouse_key, _F(0))
    R = 1 - spouse_share
    # the heirs they stand in for (المُدلى بهم)
    inter = {}
    for key, tag, n in entries:
        via = _ARHAM[key][1]
        inter.setdefault(via, set()).add(tag if via not in ("mother", "father") else "1")
    counts = {via: len(tags) for via, tags in inter.items()}
    r = faraid_solve(counts)
    if r["leftover"] > 0:
        raise ValueError("تعذّر توزيع ذوي الأرحام على من أدلوا به")
    rows = []
    for via, per in r["per_head"].items():
        group = [(k, t, n) for k, t, n in entries if _ARHAM[k][1] == via]
        if via in ("mother", "father"):
            side = _MOTHER_SIDE if via == "mother" else _FATHER_SIDE
            sub = {}
            for k, _, n in group:
                sub[side[k]] = sub.get(side[k], 0) + n
            r2 = faraid_solve(sub)
            sh2 = _equalize(r2, [("full_brothers", "full_sisters"), ("paternal_brothers", "paternal_sisters")])
            tot2 = sum(sh2.values())
            for k, _, n in group:
                part = sh2.get(side[k], _F(0)) / tot2 if tot2 else _F(0)
                same = sum(m for kk, _, m in group if side[kk] == side[k])
                part = part * n / same
                who = "الأم" if via == "mother" else "الأب"
                rows.append((_ARHAM[k][0], n, f"بمنزلة {who}، يأخذ نصيبها كإرثه منها" if via == "mother"
                             else f"بمنزلة {who}، يأخذ نصيبه كإرثه منه", R * per * part))
                if not part:
                    rows[-1] = (_ARHAM[k][0], n, f"محجوب في نصيب {who}", _F(0))
        else:
            for tag in sorted({t for _, t, _ in group}):
                members = [(k, n) for k, t, n in group if t == tag]
                heads = sum(n for _, n in members)
                label_via = _HEIRS[via][0] + (f" ({tag})" if len(inter[via]) > 1 else "")
                for k, n in members:
                    rows.append((_ARHAM[k][0] + (f" — عن طريق {label_via}" if len(inter[via]) > 1 else ""), n,
                                 f"بمنزلة {_HEIRS[via][0]}، يأخذ نصيبه" + ("، ذكرهم كأنثاهم" if len(members) > 1 or n > 1 else ""),
                                 R * per * n / heads))
    for via in counts:
        if via not in r["per_head"]:
            for k, t, n in entries:
                if _ARHAM[k][1] == via:
                    rows.append((_ARHAM[k][0], n, f"محجوب لأن {_HEIRS[via][0]} الذي يُدلي به محجوب: "
                                 + r["blocked"].get(via, ""), _F(0)))
    if spouse_key:
        notes.append("فرض الزوجية كاملًا بلا حجب ولا عول، والباقي لذوي الأرحام كما لو انفردوا.")
    return rows, notes


def _base_of(fracs):
    dens = [f.denominator for f in fracs if f]
    return _lcm(*dens) if dens else 1


def _render(title, head, rows, estate, blocked=None, notes=None, base=None):
    """rows: (label, count, why, total share of estate)."""
    per = [t / n for _, n, _, t in rows if t and n]
    base = base or _base_of(per)
    out = [f"**{title}**", " ".join(h for h in head if h).replace("{base}", str(base)), ""]
    for label, n, why, t in rows:
        if not t:
            out.append(f"- **{label}{f' (العدد {n})' if n > 1 else ''}**: {why} — لا شيء")
            continue
        line = f"- **{label}{f' (العدد {n})' if n > 1 else ''}**: {why} — {t * base} من {base}"
        if n > 1:
            line += f" (لكل واحد {t * base / n})"
        if estate:
            line += f" = {float(t) * estate:,.2f}" + (f" (لكل واحد {float(t) / n * estate:,.2f})" if n > 1 else "")
        out.append(line)
    if blocked:
        out += ["", "**المحجوبون:**"] + [f"- {k}: {v}" for k, v in blocked]
    if notes:
        out += ["", *notes]
    out += ["", "تنبيه: حساب آلي على المعتمد في المذهب الحنبلي، يُراجع فيه القاضي أو مختص الفرائض قبل الاعتماد."]
    return "\n".join(out).replace("(لكل واحد", "(لكل فرد")


def _solve_rows(counts):
    r = faraid_solve(counts)
    rows = [(_HEIRS[k][0], r["counts"][k], r["why"].get(k, ""), r["shares"][k]) for k in _HEIRS if k in r["shares"]]
    blocked = [(_HEIRS[k][0], v) for k, v in r["blocked"].items()]
    return r, rows, blocked


def _uncertain(counts, scenarios, reserve_label):
    """Give each present heir the least it gets across scenarios (اليقين) and hold back the rest."""
    res = [faraid_solve(sc) for _, sc in scenarios]
    rows = []
    for k in _HEIRS:
        if not counts.get(k):
            continue
        low = min(r["per_head"].get(k, _F(0)) * counts[k] for r in res)
        rows.append((_HEIRS[k][0], counts[k], "يُعطى الأقل من نصيبه في كل الاحتمالات (اليقين)" if low else
                     "لا يُعطى شيئًا الآن لأنه يسقط في بعض الاحتمالات", low))
    reserve = 1 - sum(t for *_, t in rows)
    detail = []
    for (label, _), r in zip(scenarios, res):
        detail.append(f"- {label}: " + "، ".join(f"{_HEIRS[k][0]} {v}" for k, v in r["shares"].items()))
    return rows, reserve, detail


def faraid_calculate(
    husband: Annotated[bool, Field(description="Husband is alive (the deceased is a woman)")] = False,
    wives: Annotated[int, Field(description="Number of wives alive (0-4; the deceased is a man)", ge=0, le=4)] = 0,
    father: Annotated[bool, Field(description="Father is alive")] = False,
    mother: Annotated[bool, Field(description="Mother is alive")] = False,
    grandfather: Annotated[bool, Field(description="Paternal grandfather (father's father) is alive")] = False,
    paternal_grandmother: Annotated[bool, Field(description="Father's mother is alive")] = False,
    maternal_grandmother: Annotated[bool, Field(description="Mother's mother is alive")] = False,
    sons: Annotated[int, Field(description="Sons", ge=0)] = 0,
    daughters: Annotated[int, Field(description="Daughters", ge=0)] = 0,
    sons_sons: Annotated[int, Field(description="Son's sons", ge=0)] = 0,
    sons_daughters: Annotated[int, Field(description="Son's daughters", ge=0)] = 0,
    great_grandsons: Annotated[int, Field(description="Sons of a son's son (ابن ابن الابن)", ge=0)] = 0,
    great_granddaughters: Annotated[int, Field(description="Daughters of a son's son (بنت ابن الابن)", ge=0)] = 0,
    gg_grandsons: Annotated[int, Field(description="ابن ابن ابن الابن", ge=0)] = 0,
    gg_granddaughters: Annotated[int, Field(description="بنت ابن ابن الابن", ge=0)] = 0,
    full_brothers: Annotated[int, Field(description="Full brothers", ge=0)] = 0,
    full_sisters: Annotated[int, Field(description="Full sisters", ge=0)] = 0,
    paternal_brothers: Annotated[int, Field(description="Paternal half-brothers (same father only)", ge=0)] = 0,
    paternal_sisters: Annotated[int, Field(description="Paternal half-sisters", ge=0)] = 0,
    maternal_brothers: Annotated[int, Field(description="Maternal half-brothers (same mother only)", ge=0)] = 0,
    maternal_sisters: Annotated[int, Field(description="Maternal half-sisters", ge=0)] = 0,
    full_nephews: Annotated[int, Field(description="Sons of full brothers", ge=0)] = 0,
    paternal_nephews: Annotated[int, Field(description="Sons of paternal half-brothers", ge=0)] = 0,
    full_uncles: Annotated[int, Field(description="Father's full brothers", ge=0)] = 0,
    paternal_uncles: Annotated[int, Field(description="Father's paternal half-brothers", ge=0)] = 0,
    full_cousins: Annotated[int, Field(description="Sons of full paternal uncles", ge=0)] = 0,
    paternal_cousins: Annotated[int, Field(description="Sons of the father's paternal half-brothers", ge=0)] = 0,
    arham: Annotated[dict | None, Field(
        description="ذوو الأرحام, used only when no heir other than a spouse exists: {category: count}. Categories: "
                    + ", ".join(_ARHAM) + ". When relatives of one category come through different people, "
                    "tag each with @n, e.g. {'daughter_son@1': 1, 'daughter_daughter@2': 2} = a son of one daughter "
                    "and two daughters of another daughter. Untagged entries of the same kind are taken to come "
                    "through one person.",
        schema={"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}})] = None,
    fetus: Annotated[str, Field(description="An unborn heir (الحمل): its relation to the deceased, one of "
                                            "child, son_child, full_sibling, paternal_sibling, maternal_sibling")] = "",
    missing: Annotated[str, Field(description="A missing heir (المفقود): the heir key of one missing person, e.g. "
                                              "'sons' or 'full_brothers'; do not count him in that field")] = "",
    khuntha: Annotated[str, Field(description="An intersex heir (الخنثى المشكل), not counted elsewhere: one of child, "
                                              "son_child, full_sibling, paternal_sibling")] = "",
    khuntha_final: Annotated[bool, Field(description="True when the khuntha died or came of age with no sign "
                                                     "(half a male's and half a female's share); False while "
                                                     "clarity is still hoped for (certainty now, the rest held)")] = False,
    estate: Annotated[float, Field(description="Net estate after funeral costs, debts and any bequest (optional)", ge=0)] = 0.0,
) -> str:
    """Divide an estate among Islamic heirs (الفرائض) by the Hanbali madhhab, the one applied in Saudi courts.

    Give only living heirs. Covers fixed shares, residuaries, exclusion (الحجب) at every level of a son's
    descendants (القريب المبارك), العول، الرد، العمريتين، المشتركة (no sharing in the Hanbali madhhab), the
    grandfather with siblings (مذهب زيد، المعادّة، الأكدرية), ذوو الأرحام by التنزيل, الحمل، المفقود،
    الخنثى المشكل. For an heir who died before the estate was divided (المناسخات) use faraid_munasakhat.
    """
    loc = dict(locals())
    if husband and wives:
        return "لا يجتمع زوج وزوجة في مسألة واحدة: الزوج يرث زوجته، والزوجات يرثن زوجهن."
    counts = {k: (1 if loc[k] is True else (0 if loc[k] is False else int(loc[k]))) for k in _HEIRS}
    specials = [x for x in (fetus, missing, khuntha) if x]
    if len(specials) > 1:
        return "احسب الحمل والمفقود والخنثى كلًّا في مسألة مستقلة؛ اجتماع أكثر من واحد منها لا تدعمه الحاسبة."
    if specials and arham:
        return "ذوو الأرحام لا يرثون مع وجود وارث محتمل (حمل أو مفقود أو خنثى)؛ احسبها بعد اتضاح حاله."
    title = "قسمة التركة على المذهب الحنبلي"

    if fetus or khuntha:
        opt = fetus or khuntha
        if opt not in _SIDE_OPTIONS or (khuntha and opt == "maternal_sibling"):
            return "قيمة غير معروفة؛ المتاح: " + "، ".join(_SIDE_OPTIONS)
        m, f = _SIDE_OPTIONS[opt]

        def plus(dm, df):
            sc = dict(counts)
            sc[m] += dm
            sc[f] += df
            return sc
    if fetus:
        scen = [("إن نزل ميتًا", plus(0, 0)), ("ذكر", plus(1, 0)), ("أنثى", plus(0, 1)), ("ذكران", plus(2, 0)),
                ("أنثيان", plus(0, 2)), ("ذكر وأنثى", plus(1, 1))]
        rows, reserve, detail = _uncertain(counts, scen, "الحمل")
        two_m = faraid_solve(scen[3][1])["shares"]
        two_f = faraid_solve(scen[4][1])["shares"]
        fetus_max = max(two_m.get(m, _F(0)), two_f.get(f, _F(0)))
        rows.append(("الموقوف حتى الوضع", 1, f"يوقف للحمل الأكثر من إرث ذكرين أو أنثيين ({fetus_max} من التركة)، "
                     "وما فضل عنه يُرد على الورثة بعد الوضع", reserve))
        return _render(title + " — مع حمل", ["تُقسم الآن من {base}."], rows, estate,
                       notes=["**الاحتمالات:**", *detail,
                              "فإذا وُلد أخذ نصيبه، ورُدّ ما بقي على مستحقه، وإن أعوز شيئًا رجع به."])
    if missing:
        if missing not in _HEIRS:
            return "اكتب نوع المفقود بمفتاح وارث، مثل sons أو full_brothers."
        alive = dict(counts)
        alive[missing] += 1
        rows, reserve, detail = _uncertain(counts, [("على أنه حي", alive), ("على أنه ميت", counts)], "المفقود")
        mshare = faraid_solve(alive)["per_head"].get(missing, _F(0))
        rows.append(("الموقوف حتى يتبين حال المفقود", 1, f"نصيب المفقود إن كان حيًا ({mshare} من التركة) "
                     "وما زاد على يقين الورثة", reserve))
        return _render(title + " — مع مفقود", ["تُقسم الآن من {base}."], rows, estate,
                       notes=["**الاحتمالات:**", *detail,
                              "فإن قدم حيًا أخذ نصيبه، وإلا فحكمه حكم ماله ويُرد الموقوف على مستحقه. "
                              "وللورثة أن يصطلحوا على ما زاد عن حق المفقود فيقتسموه."])
    if khuntha:
        male, female = faraid_solve(plus(1, 0)), faraid_solve(plus(0, 1))
        if khuntha_final:
            rows = []
            for k in _HEIRS:
                if counts.get(k):
                    t = (male["per_head"].get(k, _F(0)) + female["per_head"].get(k, _F(0))) * counts[k] / 2
                    rows.append((_HEIRS[k][0], counts[k], "نصف نصيبه على تقدير الخنثى ذكرًا ونصفه على تقديره أنثى", t))
            km = male["per_head"].get(m, _F(0))
            kf = female["per_head"].get(f, _F(0))
            rows.append(("الخنثى المشكل", 1, "نصف ميراث ذكر ونصف ميراث أنثى", (km + kf) / 2))
            return _render(title + " — مع خنثى مشكل", ["تصح من {base}."], rows, estate)
        rows, reserve, detail = _uncertain(counts, [("على أنه ذكر", plus(1, 0)), ("على أنه أنثى", plus(0, 1))], "")
        low = min(male["per_head"].get(m, _F(0)), female["per_head"].get(f, _F(0)))
        rows.append(("الخنثى", 1, "يُعطى الأقل من نصيبه ذكرًا وأنثى (اليقين)", low))
        rows.append(("الموقوف حتى يتضح حاله", 1, "", reserve - low))
        return _render(title + " — مع خنثى يُرجى اتضاحه", ["تُقسم الآن من {base}."], rows, estate,
                       notes=["**الاحتمالات:**", *detail,
                              "فإن مات أو بلغ بلا علامة أخذ نصف ميراث ذكر ونصف ميراث أنثى."])

    if not any(counts.values()) and not arham:
        return "أدخل الورثة الأحياء أولًا."
    r, rows, blocked = _solve_rows(counts)
    notes = []
    non_spouse = [k for k in r["shares"] if k not in _SPOUSES]
    spouse_key = "husband" if counts["husband"] else ("wives" if counts["wives"] else None)
    if arham and non_spouse:
        notes.append("ذوو الأرحام المذكورون لا يرثون لوجود صاحب فرض أو عصبة غير الزوجين.")
    elif arham:
        arows, anotes = faraid_arham(arham, spouse_key)
        if spouse_key:
            sp = _F(1, 2) if spouse_key == "husband" else _F(1, 4)
            rows = [(_HEIRS[spouse_key][0], counts[spouse_key], "فرض الزوجية كاملًا مع ذوي الأرحام", sp)]
        else:
            rows = []
        rows += arows
        return _render(title + " — ذوو الأرحام بالتنزيل", ["تصح من {base}."], rows, estate, blocked, anotes)
    if r["leftover"] > 0:
        notes.append("الباقي بعد فرض الزوجية لذوي الأرحام إن وُجدوا، وإلا لبيت المال؛ ولا يُرد على الزوجين في "
                     "المذهب. اذكر ذوي الأرحام لتُحسب أنصبتهم." if spouse_key else
                     "لا وارث من أصحاب الفروض ولا العصبات؛ التركة لذوي الأرحام إن وُجدوا، وإلا لبيت المال.")
    head = []
    if r["awl"]:
        head.append(f"أصل المسألة {r['awl'][0]} وعالت إلى {r['awl'][1]}، وتصح من " + "{base}.")
    else:
        head.append("تصح المسألة من {base}.")
    if r["special"] and r["special"] != "العول":
        head.append(f"المسألة من باب: {r['special']}.")
    if r["leftover"] > 0:
        rows.append(("الباقي", 1, "لذوي الأرحام أو بيت المال", r["leftover"]))
    return _render(title, head, rows, estate, blocked, notes, base=_lcm(r["base"], _base_of(
        [t / n for _, n, _, t in rows if t and n])))


def faraid_munasakhat(
    deaths: Annotated[list, Field(
        description="The deaths in order. The first is the original deceased; each later one is an heir who died "
                    "before the estate was divided. Each item: {'name': the deceased's name (required from the "
                    "second on, and it must be a name given among earlier heirs), 'heirs': {heir key: count, or a "
                    "list of names}}. Heir keys are those of faraid_calculate. Name every heir who appears again, "
                    "dies later, or inherits in more than one problem, so their shares are added together.",
        schema={"type": "array", "minItems": 2, "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "heirs": {"type": "object"}}, "required": ["heirs"]}})],
    estate: Annotated[float, Field(description="Net estate of the first deceased (optional)", ge=0)] = 0.0,
) -> str:
    """المناسخات: an heir dies before the first estate is divided. Solves each death in turn on the Hanbali
    madhhab and gathers everyone's share into one combined problem (الجامعة)."""
    totals, order, lines = {}, [], []
    auto = _count(1)
    for i, d in enumerate(deaths):
        name = (d.get("name") or "").strip()
        heirs = d.get("heirs") or {}
        counts, names = {}, {}
        for k, v in heirs.items():
            if k not in _HEIRS:
                return f"مفتاح وارث غير معروف: {k}"
            if isinstance(v, list):
                names[k] = [str(x).strip() for x in v]
                counts[k] = len(v)
            else:
                counts[k] = int(v)
        if i == 0:
            amount = _F(1)
            label = name or "الميت الأول"
        else:
            if name not in totals:
                return f"«{name}» ليس من الورثة المسمَّين في المسائل السابقة؛ سمِّه في ورثة من قبله."
            amount = totals.pop(name)
            order.remove(name)
            label = name
        r = faraid_solve(counts)
        part = [f"**المسألة {i + 1}: {label}** — تصح من {r['base']}" + (f"، ونصيبه من الأولى {amount}" if i else "")]
        for k in _HEIRS:
            if k not in r["shares"]:
                continue
            n = r["counts"][k]
            people = names.get(k) or [f"{_HEIRS[k][0]} {next(auto)} (ورثة {label})" for _ in range(n)]
            for p in people:
                totals[p] = totals.get(p, _F(0)) + amount * r["per_head"][k]
                if p not in order:
                    order.append(p)
            part.append(f"- {_HEIRS[k][0]}{f' (العدد {n})' if n > 1 else ''}: {r['why'].get(k, '')} — "
                        f"{r['shares'][k] * r['base']} من {r['base']}")
        if r["leftover"] > 0:
            part.append(f"- الباقي ({r['leftover']}) لذوي الأرحام أو بيت المال")
            totals[f"الباقي من مسألة {label}"] = amount * r["leftover"]
            order.append(f"الباقي من مسألة {label}")
        for k, v in r["blocked"].items():
            part.append(f"- {_HEIRS[k][0]}: {v}")
        lines += part + [""]
    base = _base_of(list(totals.values()))
    out = ["**المناسخات على المذهب الحنبلي**", "", *lines, f"**الجامعة: تصح من {base}**"]
    for p in order:
        t = totals[p]
        out.append(f"- {p}: {t * base} من {base}" + (f" = {float(t) * estate:,.2f}" if estate else ""))
    out += ["", "تنبيه: حساب آلي على المعتمد في المذهب الحنبلي، يُراجع فيه القاضي أو مختص الفرائض قبل الاعتماد."]
    return "\n".join(out)


# ---- Saudi official statistics (GASTAT / DataSaudi) ----
# Adapted from datasaudi-mcp, MIT License, Copyright (c) 2026 Mohsin Shabbir
# (https://pypi.org/project/datasaudi-mcp/): rewritten without dependencies for this server.
import difflib as _difflib
import urllib.error as _uerr
import urllib.parse as _uparse

_DS_BASE = "https://api.datasaudi.sa/tesseract"
_DS_TIMEOUT = 9
_DS_CATALOG = None
_DS_MAX_ROWS = 500
_DS_NOTE = "المصدر: الهيئة العامة للإحصاء عبر منصة DataSaudi (api.datasaudi.sa)."


def _ds_get(path: str, params: dict) -> dict:
    url = f"{_DS_BASE}/{path}?" + _uparse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "saudi-laws-mcp (+datasaudi)"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=_DS_TIMEOUT) as r:
                return json.loads(r.read().decode("utf-8"))
        except _uerr.HTTPError as e:
            if e.code in (429, 502, 503) and attempt < 2:
                time.sleep(0.5 * (2 ** attempt))
                continue
            detail = e.read().decode("utf-8", "replace")[:300]
            if e.code == 500:
                raise RuntimeError("الخادم لم يحتمل هذا العدد من التفصيلات (drilldowns)؛ "
                                   "احذف تفصيلًا واحدًا، فالتصفية (cut) لا تحل هذا.") from None
            raise RuntimeError(f"DataSaudi HTTP {e.code}: {detail}") from None
    raise RuntimeError("DataSaudi لا يستجيب الآن؛ أعد المحاولة بعد قليل.")


def _ds_catalog() -> dict:
    global _DS_CATALOG
    if _DS_CATALOG is None:
        cubes = _ds_get("cubes", {"locale": "en"}).get("cubes", [])
        _DS_CATALOG = {c["name"]: c for c in cubes}
    return _DS_CATALOG


def _ds_levels(cube: dict) -> list:
    return [lvl["name"] for d in cube.get("dimensions", []) for h in d.get("hierarchies", [])
            for lvl in h.get("levels", [])]


def _ds_cube(name: str) -> dict:
    cat = _ds_catalog()
    if name not in cat:
        near = _difflib.get_close_matches(name, list(cat), n=3, cutoff=0.5)
        raise ValueError(f"لا توجد مجموعة بيانات باسم {name!r}" + (f"؛ لعلك تقصد: {', '.join(near)}" if near else ""))
    return cat[name]


def _ds_table(rows: list) -> dict:
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    return {"columns": cols, "rows": [[r.get(c) for c in cols] for r in rows]}


def saudi_stats_search(
    query: Annotated[str, Field(description="English or Arabic words for the topic, e.g. 'population', "
                                            "'real estate price', 'الأجور'. Empty lists the first 25 datasets")] = "",
    scope: Annotated[str, Field(description="Where to look: 'catalog' (titles and topics), 'measures' or 'levels'")] = "catalog",
    offset: Annotated[int, Field(description="Start index for the next page of matches", ge=0)] = 0,
) -> str:
    """Search the 277 official Saudi statistical datasets (GASTAT, via DataSaudi): GDP, inflation, prices,
    trade, population, labour and wages, real-estate price index, and more. Start here, then saudi_stats_describe,
    then saudi_stats_query."""
    if scope not in ("catalog", "measures", "levels"):
        return "النطاق غير معروف؛ المتاح: catalog أو measures أو levels."
    cat = _ds_catalog()
    q = query.strip().lower()
    arabic = bool(re.search(r"[؀-ۿ]", q))

    def hits(qq):
        out = []
        for name, c in cat.items():
            ann = c.get("annotations", {})
            if scope == "catalog":
                hay = [name, c.get("caption", ""), ann.get("topic_en", ""), ann.get("subtopic_en", ""),
                       ann.get("source_name", ""), ann.get("topic_ar", ""), ann.get("subtopic_ar", ""),
                       ann.get("source_name_ar", ""), ann.get("table_ar", "")]
            elif scope == "measures":
                hay = [m["name"] for m in c.get("measures", [])]
            else:
                hay = _ds_levels(c)
            if not qq or any(qq in (h or "").lower() for h in hay):
                out.append({"name": name, "caption": c.get("caption", name),
                            "topic": ann.get("topic_ar" if arabic else "topic_en", "")})
        return out

    found = hits(q)
    if not found and " " in q:
        found = hits(q.replace(" ", "_"))
    cap = 25 if not q else 100
    page = found[offset:offset + cap]
    more = offset + len(page) < len(found)
    return json.dumps({"total_matches": len(found), "returned": len(page), "catalog_size": len(cat),
                       "complete": not more, "next_offset": offset + len(page) if more else None,
                       "results": page}, ensure_ascii=False)


def saudi_stats_describe(
    cube: Annotated[str, Field(description="Dataset name exactly as saudi_stats_search returned it")],
    level: Annotated[str, Field(description="Optional level name whose members (and their IDs) to list, e.g. 'Province'")] = "",
    locale: Annotated[str, Field(description="Language of member captions: 'ar' or 'en'")] = "ar",
) -> str:
    """Show one dataset's levels (dimensions to break the numbers by) and measures; with `level`, also list that
    level's members and IDs, which saudi_stats_query uses to filter."""
    c = _ds_cube(cube)
    out = {"cube": cube, "caption": c.get("caption", cube), "levels": _ds_levels(c),
           "measures": [m["name"] for m in c.get("measures", [])]}
    if level:
        if level not in out["levels"]:
            return f"لا يوجد مستوى {level!r}؛ المستويات المتاحة: " + "، ".join(out["levels"])
        rows = _ds_get("data.jsonrecords", {"cube": cube, "locale": "ar" if locale == "ar" else "en",
                                             "drilldowns": level, "measures": "", "limit": "200,0"}).get("data", [])
        out["members"] = _ds_table(rows)
    return json.dumps(out, ensure_ascii=False)


def saudi_stats_query(
    cube: Annotated[str, Field(description="Dataset name from saudi_stats_search")],
    drilldowns: Annotated[str, Field(description="Comma-separated level names to break the numbers by, e.g. 'Year,Province'")],
    measures: Annotated[str, Field(description="Comma-separated measure names from saudi_stats_describe")],
    cut: Annotated[str, Field(description="Optional filter 'Level=memberID', several joined by ';', e.g. 'Province=1;Year=2024'. "
                                         "Use member IDs from saudi_stats_describe, not captions")] = "",
    locale: Annotated[str, Field(description="Language of member captions in the rows: 'ar' or 'en'")] = "ar",
    limit: Annotated[int, Field(description="Rows per call, at most 500", ge=1, le=500)] = 100,
    offset: Annotated[int, Field(description="Start row, for the next page", ge=0)] = 0,
) -> str:
    """Get official Saudi statistics from one dataset as a table. Names are checked against the dataset, because
    the API silently drops unknown measures and ignores filters on unknown levels. Sum only additive measures across
    pages, never an index, average or ratio."""
    c = _ds_cube(cube)
    levels, valid_m = _ds_levels(c), [m["name"] for m in c.get("measures", [])]
    dd = [x.strip() for x in drilldowns.split(",") if x.strip()]
    ms = [x.strip() for x in measures.split(",") if x.strip()]
    if not dd:
        return "اذكر مستوى واحدًا على الأقل في drilldowns؛ المتاح: " + "، ".join(levels)
    for x in dd:
        if x not in levels:
            return f"لا يوجد مستوى {x!r} في {cube}؛ المتاح: " + "، ".join(levels)
    for x in ms:
        if x not in valid_m:
            return f"لا يوجد مقياس {x!r} في {cube}؛ المتاح: " + "، ".join(valid_m)
    params = {"cube": cube, "locale": "ar" if locale == "ar" else "en", "drilldowns": ",".join(dd),
              "measures": ",".join(ms), "limit": f"{min(limit, _DS_MAX_ROWS)},{offset}"}
    cuts = {}
    for part in [p for p in cut.split(";") if p.strip()]:
        lvl, _, mem = part.partition("=")
        lvl, mem = lvl.strip(), mem.strip()
        if lvl not in levels:
            return f"لا يمكن التصفية على {lvl!r}؛ المستويات المتاحة: " + "، ".join(levels)
        if lvl in params:
            return f"اسم المستوى {lvl!r} يتعارض مع معاملات الاستعلام."
        cuts[lvl] = mem
    params.update(cuts)
    try:
        rows = _ds_get("data.jsonrecords", params).get("data", [])
    except (TimeoutError, _uerr.URLError):
        return "الاستعلام واسع جدًا فانتهت المهلة؛ صفِّ على قيمة واحدة (سنة أو منطقة) أو قلّل التفصيلات."
    n = min(limit, _DS_MAX_ROWS)
    more = len(rows) >= n
    if not rows:
        note = "0 صفوف: الاستعلام صحيح لكن لا بيانات لهذه الشريحة (تحقق من رقم العضو في التصفية)."
    elif more:
        note = f"الصفوف {offset + 1}-{offset + len(rows)}، وهناك المزيد: أعد الطلب بـ offset={offset + len(rows)}."
    else:
        note = f"{len(rows)} صفًا (كاملة)."
    return json.dumps({"query": {"cube": cube, "drilldowns": dd, "measures": ms, "cut": cuts or None},
                       "data": _ds_table(rows), "note": note, "source": _DS_NOTE}, ensure_ascii=False)


# ---- Saudi commercial court judgments (ALARB dataset) ----
# Data: ALARB, THIQAH-RD / HarethahMo on Hugging Face, Apache License 2.0
# (https://huggingface.co/datasets/HarethahMo/ALARB, https://www.apache.org/licenses/LICENSE-2.0).
# Re-packed here as a SQLite full-text index (cases.db.gz); statute texts dropped, references kept.
import gzip as _gzip
import shutil as _shutil

CASES_URL = os.environ.get(
    "CASES_DB_URL", "https://raw.githubusercontent.com/moaidaljresh-oss/saudi-laws-mcp/main/cases.db.gz")
CASES_PATH = os.path.join(DATA_DIR, "cases.db")
_cases_db = None
_cases_lock = threading.Lock()
CASES_NOTE = ("المصدر: مجموعة ALARB (ثقة، رخصة Apache-2.0) لأحكام المحاكم التجارية السعودية المنشورة في وزارة العدل. "
              "القضايا بلا أرقام ولا تواريخ صدور، فلا يُستشهد بها برقم؛ وراجع نص المادة من saudi_laws_get_article.")


def _cases() -> sqlite3.Connection:
    global _cases_db
    with _cases_lock:
        if _cases_db is None:
            if not os.path.exists(CASES_PATH):
                os.makedirs(DATA_DIR, exist_ok=True)
                local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases.db.gz")
                gz = local if os.path.exists(local) else CASES_PATH + ".gz"
                if gz != local:
                    urllib.request.urlretrieve(CASES_URL, gz + ".part")
                    os.replace(gz + ".part", gz)
                with _gzip.open(gz, "rb") as fi, open(CASES_PATH + ".part", "wb") as fo:
                    _shutil.copyfileobj(fi, fo, 1 << 20)
                os.replace(CASES_PATH + ".part", CASES_PATH)
            _cases_db = sqlite3.connect(CASES_PATH, check_same_thread=False)
            _cases_db.row_factory = sqlite3.Row
    return _cases_db


def _case_refs(row) -> str:
    refs = json.loads(row["laws"] or "[]")
    return "؛ ".join(f"{law} م{art}" for law, art in refs) or "—"


def _law_filter(law: str, article: str) -> tuple[str, list]:
    if not law.strip():
        return "", []
    sql = " AND id IN (SELECT case_id FROM case_laws WHERE law_norm LIKE ?"
    args = [f"%{normalize(law)}%"]
    if article.strip():
        sql += " AND (article = ? OR article LIKE ?)"
        a = article.strip().translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
        args += [a, f"{a}/%"]
    return sql + ")", args


def saudi_cases_search(
    query: Annotated[str, Field(description="Arabic words describing the dispute or point of law, e.g. "
                                            "'فسخ عقد توريد لعدم السداد' or 'التعويض عن أضرار التقاضي'. "
                                            "May be empty when law is given")] = "",
    law: Annotated[str, Field(description="Optional: only cases citing this law, e.g. 'نظام الإثبات'")] = "",
    article: Annotated[str, Field(description="Optional, with law: only cases citing this article number")] = "",
    limit: Annotated[int, Field(description="Cases to return", ge=1, le=15)] = 5,
    offset: Annotated[int, Field(description="Skip this many results, for the next page", ge=0)] = 0,
) -> str:
    """Find Saudi commercial court judgments (13,341 cases) by facts, reasoning or verdict, and/or by the statute
    article the court applied. Returns case numbers in this index, the verdict and an excerpt; open one with
    saudi_cases_get."""
    db = _cases()
    lsql, largs = _law_filter(law, article)
    toks = query_tokens(query) if query.strip() else []
    if not toks and not lsql:
        return "اكتب وصف المسألة، أو حدد نظامًا (ومادة) لعرض القضايا التي طبّقته."
    rows = []
    if toks:
        for joiner in (" AND ", " OR "):
            match = joiner.join(f'"{t}"*' for t in toks)
            rows = db.execute(
                "SELECT c.*, bm25(cases_fts, 1.0, 1.5, 2.0) AS score FROM cases_fts JOIN cases c ON c.id = cases_fts.rowid "
                f"WHERE cases_fts MATCH ?{lsql.replace(' id IN', ' c.id IN')} ORDER BY score LIMIT ? OFFSET ?",
                [match, *largs, limit, offset]).fetchall()
            if rows:
                break
    else:
        rows = db.execute(f"SELECT * FROM cases WHERE 1{lsql} ORDER BY id LIMIT ? OFFSET ?",
                          [*largs, limit, offset]).fetchall()
    if not rows:
        return "لا قضايا مطابقة؛ جرّب كلمات أخرى أو أقل، أو احذف قيد النظام." + f"\n\n{CASES_NOTE}"
    out = []
    for r in rows:
        facts = r["facts"].replace("\n", " ")
        out.append(f"**قضية رقم {r['id']}**\n- الحكم: {r['verdict']}\n- من الوقائع: {facts[:350]}"
                   f"{'…' if len(facts) > 350 else ''}\n- المواد المطبّقة: {_case_refs(r)}")
    more = f"\n\nللمزيد: offset={offset + len(rows)}" if len(rows) == limit else ""
    return "\n\n".join(out) + more + f"\n\n{CASES_NOTE}"


def saudi_cases_get(
    case_id: Annotated[int, Field(description="Case number as saudi_cases_search returned it", ge=1)],
) -> str:
    """Read one Saudi commercial court judgment in full: the facts, the court's reasoning, the verdict and the
    statute articles applied."""
    r = _cases().execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
    if not r:
        return "لا توجد قضية بهذا الرقم في الفهرس (1–13341)."
    facts = "\n".join(f"{i}. {x}" for i, x in enumerate(r["facts"].split("\n"), 1))
    reas = "\n".join(f"{i}. {x}" for i, x in enumerate(r["reasoning"].split("\n"), 1))
    return (f"**قضية رقم {r['id']} — المحكمة التجارية**\n\n**الوقائع:**\n{facts}\n\n**التسبيب:**\n{reas}\n\n"
            f"**الحكم:** {r['verdict']}\n\n**المواد المطبّقة:** {_case_refs(r)}\n\n{CASES_NOTE}")


# ---- Saudi court judgments from the official portals (MOJ legal portal + Board of Grievances) ----
# Pulled from laws.moj.gov.sa (البوابة القانونية، وزارة العدل) and bog.gov.sa (المدونات القضائية، ديوان المظالم),
# which publish them as open data. Built by scripts/build_judgments.py: an index (metadata, excerpts, FTS5) plus
# full texts in shards of 200, all under data/judgments/<version>/ and fetched on demand.
JUDG_VERSION = "v2"
JUDG_BASE = os.environ.get(
    "JUDGMENTS_BASE_URL",
    f"https://raw.githubusercontent.com/moaidaljresh-oss/saudi-laws-mcp/main/data/judgments/{JUDG_VERSION}")
JUDG_DIR = os.path.join(DATA_DIR, "judgments", JUDG_VERSION)
_judg_db = None
_judg_lock = threading.Lock()
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_CT = {"ابتدائي": 1, "استئناف": 2, "عليا": 3}
JUDG_NOTE = ("المصدر: البوابة القانونية لوزارة العدل (laws.moj.gov.sa) والمدونات القضائية لديوان المظالم (bog.gov.sa)، "
             "منشورة بياناتٍ مفتوحة. أسماء الخصوم محجوبة في الأصل. الموقعان لا يفتحان إلا من داخل المملكة.")


def _fetch(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(dest + ".part", "wb") as f:
        _shutil.copyfileobj(r, f, 1 << 20)
    os.replace(dest + ".part", dest)


def _judg() -> sqlite3.Connection:
    global _judg_db
    with _judg_lock:
        if _judg_db is None:
            path = os.path.join(JUDG_DIR, "judgments.db")
            if not os.path.exists(path):
                os.makedirs(JUDG_DIR, exist_ok=True)
                with urllib.request.urlopen(f"{JUDG_BASE}/judgments.db.gz", timeout=300) as r, \
                        _gzip.GzipFile(fileobj=r) as gz, open(path + ".part", "wb") as f:
                    _shutil.copyfileobj(gz, f, 1 << 20)
                os.replace(path + ".part", path)
            _judg_db = sqlite3.connect(path, check_same_thread=False)
            _judg_db.row_factory = sqlite3.Row
    return _judg_db


def _judg_body(jid: int) -> dict:
    shard = jid // int(_judg().execute("SELECT v FROM info WHERE k = 'shard'").fetchone()[0])
    path = os.path.join(JUDG_DIR, "bodies", f"{shard:04d}.json.gz")
    if not os.path.exists(path):
        _fetch(f"{JUDG_BASE}/bodies/{shard:04d}.json.gz", path)
    with _gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f).get(str(jid), {})


def _judg_label(r) -> str:
    if r["src"] == "bog":
        kind = f" — {r['level']}" if r["level"] else ""
        return f"ديوان المظالم{kind}"
    level = {"ابتدائي": "الدرجة الأولى", "استئناف": "الاستئناف", "عليا": "المحكمة العليا"}.get(r["level"], "")
    if level and level in (r["court"] or ""):
        level = ""
    where = "، ".join(x for x in (r["court"] or "وزارة العدل", r["city"]) if x)
    return f"{where} ({level})" if level else where


def _judg_link(r) -> str:
    if r["src"] == "moj":
        return f"https://laws.moj.gov.sa/ar/JudicialDecisionsList/{_CT.get(r['level'], 1)}/{r['key']}"
    return "https://www.bog.gov.sa" + _uparse.quote(r["pdf"] or "")


def saudi_judgments_search(
    query: Annotated[str, Field(description="Arabic words describing the dispute or point of law, e.g. "
                                            "'إلغاء قرار إداري بالفصل' or 'فسخ عقد مقاولة'. May be empty when "
                                            "number or another filter is given")] = "",
    source: Annotated[str, Field(description="all, moj (وزارة العدل: commercial and other courts, all three "
                                             "levels) or bog (ديوان المظالم: administrative, plus older "
                                             "commercial and criminal collections)")] = "all",
    level: Annotated[str, Field(description="Optional. For moj: ابتدائي, استئناف or عليا. For bog: إداري, "
                                            "تجاري or جزائي")] = "",
    court: Annotated[str, Field(description="Optional court name, e.g. 'المحكمة التجارية' or 'المحكمة العمالية'")] = "",
    city: Annotated[str, Field(description="Optional city, e.g. 'الرياض'")] = "",
    year_from: Annotated[int, Field(description="Optional Hijri year, from", ge=0)] = 0,
    year_to: Annotated[int, Field(description="Optional Hijri year, to", ge=0)] = 0,
    number: Annotated[str, Field(description="Optional judgment, case or appeal number, in part or whole")] = "",
    limit: Annotated[int, Field(description="Judgments to return", ge=1, le=15)] = 5,
    offset: Annotated[int, Field(description="Skip this many results, for the next page", ge=0)] = 0,
) -> str:
    """Find published Saudi court judgments with their official numbers: the Ministry of Justice legal portal
    (first instance, appeal and Supreme Court; mostly the commercial courts) and the Board of Grievances
    collections (administrative judiciary 1402–1445H, older commercial and criminal). Search by the facts or point
    of law, and/or filter by source, level, court, city, Hijri year or number. Returns ids for
    saudi_judgments_get, with each judgment's number, court, date and an excerpt."""
    db = _judg()
    where, args = [], []
    src = (source or "all").strip().lower()
    if src in ("moj", "bog"):
        where.append("j.src = ?")
        args.append(src)
    for col, val in (("level", level), ("court", court), ("city", city)):
        if val.strip():
            where.append(f"j.{col} LIKE ?")
            args.append(f"%{val.strip()}%")
    if year_from:
        where.append("j.year >= ?")
        args.append(year_from)
    if year_to:
        where.append("j.year <= ?")
        args.append(year_to)
    if number.strip():
        num = number.strip().translate(_DIGITS)
        where.append("(j.number LIKE ? OR j.case_no LIKE ? OR j.appeal_no LIKE ?)")
        args += [f"%{num}%"] * 3
    toks = query_tokens(query.translate(_DIGITS)) if query.strip() else []
    if not toks and not where:
        return "اكتب وصف المسألة، أو حدد رقمًا أو جهة أو سنة."
    cond = (" AND " + " AND ".join(where)) if where else ""
    rows = []
    if toks:
        for joiner in (" AND ", " OR "):
            match = joiner.join(f'"{t}"*' for t in toks)
            rows = db.execute(
                "SELECT j.*, bm25(judgments_fts, 3.0, 1.0) AS score FROM judgments_fts "
                f"JOIN judgments j ON j.id = judgments_fts.rowid WHERE judgments_fts MATCH ?{cond} "
                "ORDER BY score LIMIT ? OFFSET ?", [match, *args, limit, offset]).fetchall()
            if rows:
                break
    else:
        rows = db.execute(f"SELECT j.* FROM judgments j WHERE 1{cond} ORDER BY j.year DESC, j.id LIMIT ? OFFSET ?",
                          [*args, limit, offset]).fetchall()
    if not rows:
        return "لا أحكام مطابقة؛ جرّب كلمات أخرى أو أقل، أو خفّف القيود." + f"\n\n{JUDG_NOTE}"
    out = []
    for r in rows:
        head = f"**[{r['id']}] {r['title'] or 'حكم'}**"
        bits = [f"- الجهة: {_judg_label(r)}"]
        if r["src"] == "moj":
            bits.append(f"- رقم الحكم: {r['number'] or '—'} — التاريخ: {r['date_h'] or '—'}هـ")
        else:
            bits.append(f"- رقم القضية: {r['case_no'] or '—'} — الحكم الابتدائي: {r['number'] or '—'}"
                        f" — حكم الاستئناف: {r['appeal_no'] or '—'} — الجلسة: {r['date_h'] or '—'}")
            bits.append(f"- المجموعة: {r['collection']}")
        if r["summary"]:
            bits.append(f"- {'الملخص' if r['src'] == 'bog' else 'من المنطوق'}: {r['summary']}")
        out.append(head + "\n" + "\n".join(bits))
    more = f"\n\nللمزيد: offset={offset + len(rows)}" if len(rows) == limit else ""
    return "\n\n".join(out) + more + f"\n\n{JUDG_NOTE}"


def saudi_judgments_get(
    judgment_id: Annotated[int, Field(description="The id in square brackets from saudi_judgments_search", ge=1)],
) -> str:
    """Read one published Saudi court judgment in full: its official numbers, court and date, the full text (or
    facts and reasons for Board of Grievances judgments), any appeal ruling, and a link to the official page."""
    r = _judg().execute("SELECT * FROM judgments WHERE id = ?", (judgment_id,)).fetchone()
    if not r:
        n = _judg().execute("SELECT v FROM info WHERE k = 'count'").fetchone()[0]
        return f"لا يوجد حكم بهذا المعرّف (1–{n})."
    b = _judg_body(judgment_id)
    parts = [f"**{r['title'] or 'حكم'}**", f"- الجهة: {_judg_label(r)}"]
    if r["src"] == "moj":
        parts.append(f"- رقم الحكم: {r['number'] or '—'} — التاريخ: {r['date_h'] or '—'}هـ")
        if r["appeal_no"]:
            parts.append(f"- الاستئناف: {r['appeal_no']} — {r['appeal_court'] or ''} {r['appeal_date'] or ''}")
    else:
        parts.append(f"- المجموعة: {r['collection']}")
        parts.append(f"- رقم القضية: {r['case_no'] or '—'} — الحكم الابتدائي: {r['number'] or '—'} — "
                     f"حكم الاستئناف: {r['appeal_no'] or '—'} — تاريخ الجلسة: {r['date_h'] or '—'}")
        if r["summary"]:
            parts.append(f"\n**الملخص:** {r['summary']}")
        if r["rules"]:
            parts.append(f"**الأنظمة المطبقة:** {r['rules']}")
    names = [("text", "نص الحكم"), ("facts", "الوقائع"), ("reasons", "الأسباب"), ("ruling", "المنطوق"),
             ("operative", "المنطوق"), ("appeal_text", "حكم الاستئناف"), ("appeal_reasons", "أسباب الاستئناف"),
             ("appeal_ruling", "منطوق الاستئناف")]
    for k, label in names:
        if b.get(k):
            parts.append(f"\n**{label}:**\n{b[k]}")
    if r["src"] == "bog" and not (b.get("facts") or b.get("reasons")):
        parts.append("\n(هذه المجموعة منشورة ملفاتِ PDF دون نص؛ النص في الرابط الرسمي أدناه.)")
    parts.append(f"\nالرابط الرسمي: {_judg_link(r)}\n\n{JUDG_NOTE}")
    return "\n".join(parts)


# ---- MCP over Streamable HTTP (stateless, JSON responses) ----
TOOLS = {
    "saudi_laws_list_laws": ("قائمة الأنظمة", saudi_laws_list_laws),
    "saudi_laws_search": ("البحث في مواد الأنظمة", saudi_laws_search),
    "saudi_laws_get_article": ("نص مادة", saudi_laws_get_article),
    "saudi_laws_get_law_articles": ("مواد نظام متتابعة", saudi_laws_get_law_articles),
    "saudi_laws_define": ("التعريفات النظامية", saudi_laws_define),
    "faraid_calculate": ("حاسبة المواريث", faraid_calculate),
    "faraid_munasakhat": ("المناسخات", faraid_munasakhat),
    "saudi_stats_search": ("البحث في الإحصاءات السعودية", saudi_stats_search),
    "saudi_stats_describe": ("وصف مجموعة إحصائية", saudi_stats_describe),
    "saudi_stats_query": ("استعلام إحصائي", saudi_stats_query),
    "saudi_cases_search": ("البحث في أحكام المحاكم التجارية", saudi_cases_search),
    "saudi_cases_get": ("نص حكم تجاري", saudi_cases_get),
    "saudi_judgments_search": ("البحث في الأحكام القضائية المنشورة", saudi_judgments_search),
    "saudi_judgments_get": ("نص حكم قضائي", saudi_judgments_get),
}
PROTOCOLS = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]
_JSON = {int: "integer", str: "string", bool: "boolean", float: "number"}


def _schema(fn) -> dict:
    hints = typing.get_type_hints(fn, include_extras=True)
    props, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        ann = hints[name]
        meta = {}
        if typing.get_origin(ann) is Annotated:
            ann, *extras = typing.get_args(ann)
            for e in extras:
                if isinstance(e, dict):
                    meta = e
        nullable = False
        if typing.get_origin(ann) in (typing.Union, getattr(__import__("types"), "UnionType", None)):
            args = [a for a in typing.get_args(ann) if a is not type(None)]
            nullable, ann = True, args[0]
        prop = dict(meta["schema"]) if "schema" in meta else {"type": _JSON[ann]}
        if nullable:
            prop["type"] = [prop["type"], "null"]
        if "description" in meta:
            prop["description"] = meta["description"]
        if "ge" in meta:
            prop["minimum"] = meta["ge"]
        if "le" in meta:
            prop["maximum"] = meta["le"]
        if p.default is not inspect.Parameter.empty:
            prop["default"] = p.default
        else:
            required.append(name)
        props[name] = prop
    return {"type": "object", "properties": props, "required": required}


def _tool_list() -> list:
    return [
        {
            "name": name,
            "title": title,
            "description": inspect.getdoc(fn),
            "inputSchema": _schema(fn),
            "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True,
                            "openWorldHint": False},
        }
        for name, (title, fn) in TOOLS.items()
    ]


def _call(name: str, args: dict) -> dict:
    if name not in TOOLS:
        raise KeyError(name)
    fn = TOOLS[name][1]
    params = inspect.signature(fn).parameters
    clean = {k: v for k, v in (args or {}).items() if k in params}
    schema = _schema(fn)["properties"]
    for k, v in list(clean.items()):
        t = schema[k]["type"]
        if (t == "integer" or (isinstance(t, list) and "integer" in t)) and isinstance(v, str) and v.strip().isdigit():
            clean[k] = int(v)
        lo, hi = schema[k].get("minimum"), schema[k].get("maximum")
        if isinstance(clean[k], int):
            if lo is not None and clean[k] < lo:
                clean[k] = lo
            if hi is not None and clean[k] > hi:
                clean[k] = hi
    missing = [k for k in _schema(fn)["required"] if k not in clean]
    if missing:
        return {"content": [{"type": "text", "text": f"ناقص: {', '.join(missing)}"}], "isError": True}
    try:
        text = fn(**clean)
        return {"content": [{"type": "text", "text": text}], "isError": False}
    except Exception as e:  # report tool failures to the model rather than as protocol errors
        return {"content": [{"type": "text", "text": f"تعذّر التنفيذ: {e}"}], "isError": True}


def _handle(msg: dict) -> dict | None:
    mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
    if mid is None:
        return None  # notification
    try:
        if method == "initialize":
            asked = params.get("protocolVersion")
            result = {
                "protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[1],
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "saudi_laws_mcp", "title": "الأنظمة السعودية", "version": "1.0.0"},
                "instructions": INSTRUCTIONS,
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": _tool_list()}
        elif method == "tools/call":
            result = _call(params.get("name"), params.get("arguments") or {})
        elif method in ("resources/list", "prompts/list"):
            result = {method.split("/")[0]: []}
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}
    except KeyError as e:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"Unknown tool: {e}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


async def _read_body(receive) -> bytes:
    body = b""
    while True:
        m = await receive()
        body += m.get("body", b"")
        if not m.get("more_body"):
            return body


async def _send(send, status: int, body: bytes = b"", ctype: str = "application/json") -> None:
    headers = [(b"content-type", ctype.encode()), (b"access-control-allow-origin", b"*")]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            m = await receive()
            if m["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif m["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
    if scope["type"] != "http":
        return
    method = scope["method"]
    if method == "OPTIONS":
        return await _send(send, 204)
    if method == "GET" and scope["path"].rstrip("/") in ("", "/health"):
        return await _send(send, 200, "saudi_laws_mcp is running. MCP endpoint: /mcp".encode(), "text/plain; charset=utf-8")
    if method != "POST":
        return await _send(send, 405, b'{"error":"Use POST for MCP requests."}')
    try:
        payload = json.loads(await _read_body(receive) or b"null")
    except ValueError:
        err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        return await _send(send, 400, json.dumps(err).encode())
    if isinstance(payload, list):
        out = [r for r in (_handle(m) for m in payload) if r is not None]
    else:
        out = _handle(payload) if isinstance(payload, dict) else None
    if not out:
        return await _send(send, 202)
    await _send(send, 200, json.dumps(out, ensure_ascii=False).encode("utf-8"))
