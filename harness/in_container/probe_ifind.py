import iris
def rows(s):
    return [list(r) for r in iris.sql.exec(s)]
for cls in ("%iFind.Index.Basic", "%iFind.Index.Minimal",
            "%iFind.Index.Semantic", "%iFind.Index.Analytic"):
    q = "SELECT COUNT(*) FROM %Dictionary.CompiledClass WHERE ID = '" + cls + "'"
    try:
        print(f"{cls:<26} present={rows(q)[0][0]}")
    except Exception as e:
        print(f"{cls:<26} ERR {e}")
