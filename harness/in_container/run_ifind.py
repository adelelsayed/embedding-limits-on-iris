"""IRIS native full-text (iFind) on LIMIT-small, vs the same vector arm.

Answers: can IRIS itself close the LIMIT gap with the tool it already ships,
without bolting on an external BM25 engine?
"""
from __future__ import annotations
import os, re, sys, time, json
import iris

EXPORT = os.environ.get("LIMIT_EXPORT", "/opt/limit/export_t")
TBL = "LIMITX.DocText"


def sql(stmt, *p):
    return iris.sql.exec(stmt, *p) if p else iris.sql.exec(stmt)


def rows(stmt, *p):
    return [list(r) for r in sql(stmt, *p)]


def try_sql(stmt, label):
    try:
        sql(stmt)
        print(f"   OK   {label}")
        return True
    except Exception as e:
        print(f"   FAIL {label}: {str(e)[:160]}")
        return False


corpus = json.load(open(f"{EXPORT}/corpus.json", encoding="utf-8"))
queries = json.load(open(f"{EXPORT}/queries.json", encoding="utf-8"))
qrels = json.load(open(f"{EXPORT}/qrels.json", encoding="utf-8"))

ids = [d["_id"] for d in corpus]
idx = {d: i for i, d in enumerate(ids)}
gold = {}
for r in qrels:
    if int(r["score"]) > 0:
        gold.setdefault(r["query-id"], set()).add(idx[r["corpus-id"]])

print(f"corpus {len(corpus)} docs | queries {len(queries)} | qrels {len(qrels)}")

try:
    sql(f"DROP TABLE {TBL}")
    print("   dropped existing table")
except Exception:
    pass

sql(f"CREATE TABLE {TBL} (DocId INT PRIMARY KEY, Body VARCHAR(4000))")
print(f"   created {TBL}")
t0 = time.time()
for i, d in enumerate(corpus):
    body = (d.get("title", "") + " " + d["text"]).strip()
    sql(f"INSERT INTO {TBL} (DocId, Body) VALUES (?, ?)", i, body)
print(f"   inserted {len(corpus)} rows in {time.time()-t0:.1f}s")

# iFind index. Analytic carries ranking data; Basic is match-only.
made = None
for kind in ("%iFind.Index.Analytic", "%iFind.Index.Semantic",
             "%iFind.Index.Basic"):
    stmt = (f"CREATE INDEX bodyft ON {TBL} (Body) AS {kind} "
            f"(LANGUAGE='en')")
    if try_sql(stmt, f"CREATE INDEX AS {kind} (LANGUAGE=en)"):
        made = kind
        break
    stmt = f"CREATE INDEX bodyft ON {TBL} (Body) AS {kind}"
    if try_sql(stmt, f"CREATE INDEX AS {kind}"):
        made = kind
        break
if not made:
    print("no iFind index could be created via DDL")
    sys.exit(2)
print(f"   iFind index built: {made}")


def search_terms(qtext):
    """LIMIT queries are 'Who likes <Entity>?' -> the entity is the query."""
    m = re.match(r"\s*who likes\s+(.*?)\s*\?*\s*$", qtext, re.I)
    core = m.group(1) if m else qtext
    return core.replace("'", "''")


FORMS = [
    ("rank-ordered",
     lambda q, k: f"SELECT TOP {k} DocId FROM {TBL} "
                  f"WHERE %ID %FIND search_index(bodyft, '{q}') "
                  f"ORDER BY %iFind.Rank(bodyft) DESC"),
    ("match-only",
     lambda q, k: f"SELECT TOP {k} DocId FROM {TBL} "
                  f"WHERE %ID %FIND search_index(bodyft, '{q}')"),
]

form = None
probe = search_terms(queries[0]["text"])
for name, build in FORMS:
    try:
        r = rows(build(probe, 2))
        print(f"   query form '{name}' works -> {r}")
        form = build
        break
    except Exception as e:
        print(f"   query form '{name}' failed: {str(e)[:160]}")
if form is None:
    sys.exit(3)

print(f"\n{'k':>4} {'recall@k':>10} {'ms/query':>10}")
for k in (2, 5, 10, 20):
    hits = total = 0
    t0 = time.time()
    for q in queries:
        g = gold.get(q["_id"], set())
        if not g:
            continue
        got = {r[0] for r in rows(form(search_terms(q["text"]), k))}
        hits += len(got & g)
        total += len(g)
    ms = (time.time() - t0) * 1000.0 / max(1, len(queries))
    print(f"{k:>4} {hits/total:>10.4f} {ms:>10.2f}")
