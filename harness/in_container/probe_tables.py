import iris
def rows(s):
    return [list(r) for r in iris.sql.exec(s)]
q = ("SELECT TABLE_NAME FROM INFORMATION_SCHEMA.TABLES "
     "WHERE TABLE_SCHEMA = 'LIMITX' ORDER BY TABLE_NAME")
for r in rows(q):
    t = r[0]
    try:
        n = rows("SELECT COUNT(*) FROM LIMITX." + t)[0][0]
    except Exception as e:
        n = "ERR " + str(e)[:60]
    print(f"  LIMITX.{t:<22} rows={n}")
