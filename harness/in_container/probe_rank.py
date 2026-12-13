import iris
def rows(s, *p):
    return [list(r) for r in (iris.sql.exec(s, *p) if p else iris.sql.exec(s))]

q = "Joshua Trees"
FORMS = [
  ("generated proc, %ID + string",
   f"SELECT TOP 5 DocId, LIMITX.DocText_bodyftRank(%ID,'{q}') AS r FROM LIMITX.DocText "
   f"WHERE %ID %FIND search_index(bodyft,'{q}') ORDER BY r DESC"),
  ("generated proc, DocId + string",
   f"SELECT TOP 5 DocId, LIMITX.DocText_bodyftRank(DocId,'{q}') AS r FROM LIMITX.DocText "
   f"WHERE %ID %FIND search_index(bodyft,'{q}') ORDER BY r DESC"),
  ("%iFind.Rank with quoted index",
   f"SELECT TOP 5 DocId, %iFind.Rank('bodyft','{q}') AS r FROM LIMITX.DocText "
   f"WHERE %ID %FIND search_index(bodyft,'{q}') ORDER BY r DESC"),
  ("search_index with rank arg",
   f"SELECT TOP 5 DocId FROM LIMITX.DocText "
   f"WHERE %ID %FIND search_index(bodyft,'{q}','e') ORDER BY DocId"),
]
for name, stmt in FORMS:
    try:
        print(f"OK   {name}\n     -> {rows(stmt)}")
    except Exception as e:
        print(f"FAIL {name}: {str(e)[:130]}")
