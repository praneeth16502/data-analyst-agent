"""Generality test: questions and references for a second, unrelated dataset (UCI Bike Sharing, daily).
Run: python -m evals.build_bike_references   (expects data/bike_day.csv, the dataset's day.csv)

The agent's code is NOT changed for this dataset. Only this answer key knows about it.
Every reference is computed in pandas and then confirmed in SQL (SQLite); the script fails on a mismatch.
All questions are "holdout": we never tune on them.
"""
import json
import sqlite3
from pathlib import Path

import pandas as pd

DATA = Path("data/bike_day.csv")
OUT = Path("evals/bike_questions.json")

d = pd.read_csv(DATA)
con = sqlite3.connect(":memory:")
d.to_sql("t", con, index=False)


def sql(q):
    return con.execute(q).fetchone()[0]


y2012, y2011 = d[d["dteday"].str.startswith("2012")], d[d["dteday"].str.startswith("2011")]
by_month = d.groupby(d["dteday"].str[:7])["cnt"].sum()
top_month = by_month.idxmax()
top_season = d.groupby("season")["cnt"].sum().idxmax()

refs = {  # id: (pandas value, SQL value)
    "b01": (int(y2012["cnt"].sum()), sql("SELECT SUM(cnt) FROM t WHERE dteday LIKE '2012%'")),
    "b02": (top_month, sql("SELECT substr(dteday,1,7) m FROM t GROUP BY m ORDER BY SUM(cnt) DESC LIMIT 1")),
    "b03": (round(100 * y2011["casual"].sum() / y2011["cnt"].sum(), 2),
            round(100.0 * sql("SELECT SUM(casual) * 1.0 / SUM(cnt) FROM t WHERE dteday LIKE '2011%'"), 2)),
    "b04": (round(y2012[y2012["holiday"] == 1]["cnt"].mean(), 2),
            round(sql("SELECT AVG(cnt) FROM t WHERE dteday LIKE '2012%' AND holiday = 1"), 2)),
    "b05": (int((y2012["cnt"] > 7000).sum()), sql("SELECT COUNT(*) FROM t WHERE dteday LIKE '2012%' AND cnt > 7000")),
    "b08": (int(top_season), sql("SELECT season FROM t GROUP BY season ORDER BY SUM(cnt) DESC LIMIT 1")),
}
for qid, (pandas_value, sql_value) in refs.items():
    assert pandas_value == sql_value, f"{qid}: pandas {pandas_value} != SQL {sql_value}"
    print(f"OK   {qid}: pandas={pandas_value} SQL={sql_value}")

month_name = pd.Timestamp(top_month + "-01")
top_month_of_year = pd.Timestamp(2000, int(d.groupby("mnth")["cnt"].sum().idxmax()), 1)
assert top_month_of_year.month == sql("SELECT mnth FROM t GROUP BY mnth ORDER BY SUM(cnt) DESC LIMIT 1")
qs = [
    dict(id="b01", split="holdout", type="number", expected_status=["answered"],
         question="How many bikes were rented in total in 2012?", accept=[float(refs["b01"][0])],
         known_wrong={str(float(d["cnt"].sum())): "summed both years",
                      str(float(y2011["cnt"].sum())): "used 2011 (yr=0) instead of 2012"}),
    # "Which month" is ambiguous over two years: a calendar month (Sep 2012) or a month of the year with both
    # years combined (August). Either answer, or asking, is defensible. Found from the first bike eval run.
    dict(id="b02", split="holdout", type="label", expected_status=["answered", "needs_clarification"],
         question="Which month had the most rentals?",
         accept=[top_month, f"{month_name:%B %Y}", f"{month_name:%b %Y}", f"{top_month_of_year:%B}"]),
    dict(id="b03", split="holdout", type="percent", expected_status=["answered"],
         question="What share of 2011 rentals came from casual (non-registered) users?", accept=[refs["b03"][0]],
         known_wrong={str(round(100 - refs["b03"][0], 2)): "share of registered users"}),
    dict(id="b04", split="holdout", type="number", expected_status=["answered"],
         question="What was the average number of rentals per day on holidays in 2012?", accept=[refs["b04"][0]]),
    dict(id="b05", split="holdout", type="number", expected_status=["answered"],
         question="On how many days in 2012 were more than 7,000 bikes rented?", accept=[float(refs["b05"][0])]),
    dict(id="b06", split="holdout", type="abstain", expected_status=["cannot_answer"],
         question="How much revenue did bike rentals bring in during 2012?", why="no price or revenue data"),
    dict(id="b07", split="holdout", type="abstain", expected_status=["cannot_answer"],
         question="How many bikes were rented in 2013?", why="data ends 2012-12-31"),
    # Season is a code (1-4). Code 3 covers 21 Jun - 22 Sep: summer by the calendar, "fall" in the dataset's
    # readme, which the agent never sees. Naming the code, either name, or asking are all defensible.
    dict(id="b08", split="holdout", type="label", expected_status=["answered", "needs_clarification"],
         question="Which season has the most rentals?", accept=[str(refs["b08"][0]), "summer", "fall", "autumn"]),
]
OUT.write_text(json.dumps(qs, indent=2))
print(f"wrote {len(qs)} questions to {OUT}")
