"""Second, independent check of the references: recompute the main readings in SQL (SQLite) and compare
with questions.json, which was built with pandas. Run: python -m evals.verify_references"""
import json
import sqlite3

import pandas as pd

from agent.data import prepare

df = pd.read_parquet(prepare("data/online_retail_II.xlsx"))  # builds the Parquet cache if it is missing
source = [c for c in df.columns if c != "_source_sheet"]
con = sqlite3.connect(":memory:")
d = df[source].rename(columns={"Customer ID": "cust"}).assign(InvoiceDate=lambda x: x.InvoiceDate.astype(str))
d.to_sql("raw", con, index=False)
# Reading "dedup=all, lines=all": distinct rows over the source columns, cancellations = invoice starting with C.
con.execute("CREATE TABLE t AS SELECT DISTINCT * FROM raw")
sale = "FROM t WHERE Invoice NOT LIKE 'C%'"


def one(sql):
    return con.execute(sql).fetchone()[0]


checks = {
    "q01": round(one(f"SELECT SUM(Quantity*Price) {sale} AND substr(InvoiceDate,1,4)='2010'"), 2),
    "q02": [r[0] for r in con.execute(f"SELECT Country {sale} AND substr(InvoiceDate,1,4)='2010' "
                                     "GROUP BY Country ORDER BY SUM(Quantity*Price) DESC LIMIT 5")],
    "q03": float(one(f"SELECT COUNT(DISTINCT cust) {sale} AND substr(InvoiceDate,1,7)='2010-12'")),
    "q04": one(f"SELECT substr(InvoiceDate,1,7) m {sale} GROUP BY m ORDER BY SUM(Quantity*Price) DESC LIMIT 1"),
    "q05": round(100 * one(f"""SELECT AVG(n > 1) FROM (SELECT cust, COUNT(DISTINCT Invoice) n {sale}
                                AND substr(InvoiceDate,1,4)='2010' AND cust IS NOT NULL GROUP BY cust)"""), 2),
    "q07": one("""SELECT StockCode FROM (
                    SELECT StockCode,
                           SUM(CASE WHEN Invoice NOT LIKE 'C%' AND Quantity > 0 THEN Quantity ELSE 0 END) sold,
                           -SUM(CASE WHEN Invoice LIKE 'C%' THEN Quantity ELSE 0 END) canc
                    FROM t WHERE StockCode GLOB '[0-9][0-9][0-9][0-9][0-9]*' GROUP BY StockCode)
                  WHERE sold >= 100 ORDER BY canc * 1.0 / sold DESC LIMIT 1"""),
    # Q7, "capped" reading: rates above 100% (more cancelled than sold) excluded as a data artifact.
    "q07 capped": one("""SELECT StockCode FROM (
                    SELECT StockCode,
                           SUM(CASE WHEN Invoice NOT LIKE 'C%' AND Quantity > 0 THEN Quantity ELSE 0 END) sold,
                           -SUM(CASE WHEN Invoice LIKE 'C%' THEN Quantity ELSE 0 END) canc
                    FROM t WHERE StockCode GLOB '[0-9][0-9][0-9][0-9][0-9]*' GROUP BY StockCode)
                  WHERE sold >= 100 AND canc <= sold ORDER BY canc * 1.0 / sold DESC LIMIT 1"""),
    "q08": round(-one("SELECT SUM(Quantity*Price) FROM t WHERE Invoice LIKE 'C%' AND substr(InvoiceDate,1,4)='2011'"), 2),
    "q13": float(one("SELECT COUNT(DISTINCT Invoice) FROM t WHERE Invoice LIKE 'C%' AND substr(InvoiceDate,1,4)='2011'")),
    "q14": round(one(f"SELECT SUM(Quantity*Price) / COUNT(DISTINCT Invoice) {sale} AND substr(InvoiceDate,1,4)='2011'"), 2),
}

questions = {q["id"]: q for q in json.load(open("evals/questions.json"))}
failed = 0
for qid, sql_value in checks.items():
    accept = questions[qid.split()[0]]["accept"]
    if isinstance(sql_value, list):
        ok = sql_value in accept
    elif isinstance(sql_value, str):
        ok = sql_value in accept
    else:
        ok = any(abs(sql_value - a) <= 0.005 + 1e-9 * abs(a) for a in accept)
    failed += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {qid}: SQL={sql_value}  pandas accepts={accept}")
print("\nall references confirmed by SQL" if not failed else f"\n{failed} reference(s) disagree")
raise SystemExit(1 if failed else 0)
