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
    "published in Umm Al-Qura, and amendments after the compilation date may be missing."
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



# ---- MCP over Streamable HTTP (stateless, JSON responses) ----
TOOLS = {
    "saudi_laws_list_laws": ("قائمة الأنظمة", saudi_laws_list_laws),
    "saudi_laws_search": ("البحث في مواد الأنظمة", saudi_laws_search),
    "saudi_laws_get_article": ("نص مادة", saudi_laws_get_article),
    "saudi_laws_get_law_articles": ("مواد نظام متتابعة", saudi_laws_get_law_articles),
    "saudi_laws_define": ("التعريفات النظامية", saudi_laws_define),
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
        prop = {"type": _JSON[ann]}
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
