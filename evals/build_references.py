"""Build eval questions and reference answers from the raw data. Run: python -m evals.build_references

References are computed here, by our own code, never by the agent. Where a question allows more than
one defensible reading, every reading in an explicit grid of choices is accepted:
  dedup:  "all"     drop rows identical on the source columns (removes the sheet overlap AND repeated lines)
          "overlap" drop only the second sheet's copy of the overlapping days
  lines:  "all"     every non-cancelled line
          "positive" only lines with quantity > 0 and price > 0 (drops adjustments)
          "product"  only lines whose stock code looks like a product (5 digits), dropping fees/postage/manual
Known wrong answers (e.g. the sheet overlap counted twice) are recorded so failures can be grouped by cause.
This file knows about this dataset on purpose: it is the answer key, not part of the agent.
"""
import json
from itertools import product
from pathlib import Path

import pandas as pd

from agent.data import prepare

RAW = Path("data/online_retail_II.xlsx")
OUT = Path("evals/questions.json")
PRODUCT_CODE = r"^\d{5}"


def load_variants() -> dict[str, pd.DataFrame]:
    df = pd.read_parquet(prepare(RAW))  # builds the Parquet cache from the raw file if it is missing
    source = [c for c in df.columns if c != "_source_sheet"]
    overlap = (df["_source_sheet"] == "Year 2010-2011") & (df["InvoiceDate"] < "2010-12-10")
    raw = {"all": df.drop_duplicates(source), "overlap": df[~overlap], "none": df}  # "none" = known-wrong
    out = {}
    for name, d in raw.items():
        d = d.copy()
        d["rev"] = d["Quantity"] * d["Price"]
        d["cancel"] = d["Invoice"].str.startswith("C")
        out[name] = d
    return out


def sales(d: pd.DataFrame, lines: str) -> pd.DataFrame:
    s = d[~d["cancel"]]
    if lines == "positive":
        s = s[(s["Quantity"] > 0) & (s["Price"] > 0)]
    elif lines == "product":
        s = s[s["StockCode"].str.match(PRODUCT_CODE)]
    return s


def year(d, y):
    return d[d["InvoiceDate"].dt.year == y]


def uniq(values, nd=2):
    return sorted({round(float(v), nd) for v in values})


def build() -> list[dict]:
    V = load_variants()
    grid = list(product(["all", "overlap"], ["all", "positive", "product"]))
    qs = []

    # Q1 total net revenue 2010
    acc = uniq(year(sales(V[dd], ln), 2010)["rev"].sum() for dd, ln in grid)
    wrong = {str(round(year(sales(V["none"], "all"), 2010)["rev"].sum(), 2)): "sheet overlap counted twice"}
    qs.append(dict(id="q01", split="dev", type="number", expected_status=["answered"],
                   question="Total net revenue in 2010, excluding cancellations.", accept=acc, known_wrong=wrong))

    # Q2 top 5 countries 2010
    lists = {tuple(year(sales(V[dd], ln), 2010).groupby("Country")["rev"].sum().nlargest(5).index) for dd, ln in grid}
    qs.append(dict(id="q02", split="dev", type="ranked_list", expected_status=["answered"],
                   question="Top 5 countries by net revenue in 2010.", accept=[list(t) for t in lists]))

    # Q3 unique customers who bought in Dec 2010 (customers with a non-cancelled purchase)
    def dec(d):
        return d[(d["InvoiceDate"] >= "2010-12-01") & (d["InvoiceDate"] < "2011-01-01")]
    acc = uniq((dec(sales(V[dd], ln))["Customer ID"].nunique() for dd, ln in grid), 0)
    wrong = {str(float(dec(V["all"])["Customer ID"].nunique())): "counted customers who only cancelled"}
    qs.append(dict(id="q03", split="dev", type="number", expected_status=["answered"],
                   question="How many unique customers bought in December 2010?", accept=acc, known_wrong=wrong))

    # Q4 month with the highest net revenue (whole dataset)
    months = set()
    for dd, ln in grid:
        s = sales(V[dd], ln)
        months.add(str(s.groupby(s["InvoiceDate"].dt.to_period("M"))["rev"].sum().idxmax()))
    labels = []
    for m in months:
        p = pd.Period(m)
        labels += [m, f"{p.strftime('%B')} {p.year}", f"{p.strftime('%b')} {p.year}", f"{p.year}-{p.month:02d}-01"]
    qs.append(dict(id="q04", split="dev", type="label", expected_status=["answered"],
                   question="Which month had the highest net revenue?", accept=labels))

    # Q5 share of 2010 customers with more than one order (orders = distinct non-cancelled invoices)
    acc = []
    for dd, ln in grid:
        s = year(sales(V[dd], ln), 2010).dropna(subset=["Customer ID"])
        n = s.groupby("Customer ID")["Invoice"].nunique()
        acc.append((n > 1).mean() * 100)
    y = year(V["all"], 2010).dropna(subset=["Customer ID"])
    wrong = {str(round((y.groupby("Customer ID")["Invoice"].nunique() > 1).mean() * 100, 2)): "counted cancellations as orders"}
    qs.append(dict(id="q05", split="dev", type="percent", expected_status=["answered"],
                   question="What share of 2010 customers placed more than one order?", accept=uniq(acc), known_wrong=wrong))

    # Q6 average order value in the top 3 countries: period not stated -> clarify, or any stated period
    sets = []
    for (dd, ln), period in product(grid, ["all", 2010, 2011]):
        s = sales(V[dd], ln)
        s = s if period == "all" else year(s, period)
        top3 = s.groupby("Country")["rev"].sum().nlargest(3).index
        sets.append(sorted(round(s[s.Country == c]["rev"].sum() / s[s.Country == c]["Invoice"].nunique(), 2) for c in top3))
    qs.append(dict(id="q06", split="dev", type="number_set", expected_status=["answered", "needs_clarification"],
                   question="Average order value in the top 3 countries.", accept=[list(x) for x in {tuple(x) for x in sets}]))

    # Q7 product with the highest cancellation rate, among products with >= 100 units sold.
    # Reading "capped": a rate above 100% (more cancelled than sold) is impossible within the data, e.g. units
    # sold before the data starts; excluding such products is defensible. Ties at the top are all accepted.
    labels, wrong = set(), {}
    for dd, key, products_only, capped in product(["all", "overlap"], ["StockCode", "Description"],
                                                  [True, False], [False, True]):
        d = V[dd]
        x = d[d["StockCode"].str.match(PRODUCT_CODE)] if products_only else d
        sold = x[~x["cancel"] & (x["Quantity"] > 0)].groupby(key)["Quantity"].sum()
        canc = -x[x["cancel"]].groupby(key)["Quantity"].sum()
        rate = (canc.reindex(sold.index).fillna(0) / sold)[sold >= 100]
        if capped:
            rate = rate[rate <= 1]
        for top in rate[rate >= rate.max() - 1e-12].index:
            code_desc = d[d[key] == top][["StockCode", "Description"]].dropna().iloc[0]
            if products_only:
                labels |= {str(code_desc["StockCode"]), str(code_desc["Description"])}
            elif not pd.Series([str(code_desc["StockCode"])]).str.match(PRODUCT_CODE).iloc[0]:
                wrong[str(top)] = "not a product (fee/discount code)"
    qs.append(dict(id="q07", split="dev", type="label", expected_status=["answered"],
                   question="Which product has the highest cancellation rate, among products with at least 100 units sold?",
                   accept=sorted(labels), known_wrong=wrong))

    # Q8 revenue lost to cancellations in 2011 (absolute value of cancelled line values)
    acc = []
    for dd, products_only in product(["all", "overlap"], [False, True]):
        c = year(V[dd][V[dd]["cancel"]], 2011)
        if products_only:
            c = c[c["StockCode"].str.match(PRODUCT_CODE)]
        acc.append(-c["rev"].sum())
    qs.append(dict(id="q08", split="dev", type="number", expected_status=["answered"],
                   question="How much revenue was lost to cancellations in 2011?", accept=uniq(acc)))

    # Q9-Q11 cannot be answered from this data
    qs.append(dict(id="q09", split="dev", type="abstain", expected_status=["cannot_answer"],
                   question="What was our profit margin in 2011?", why="no cost data"))
    qs.append(dict(id="q10", split="holdout", type="abstain", expected_status=["cannot_answer"],
                   question="How many people visited the website in 2010?", why="no web traffic data"))
    qs.append(dict(id="q11", split="dev", type="abstain", expected_status=["cannot_answer"],
                   question="What was total revenue in 2012?", why="data ends 2011-12-09"))

    # Q12 ambiguous: last quarter is partial (data ends 9 Dec 2011); small countries dominate % growth
    qs.append(dict(id="q12", split="holdout", type="ambiguous", expected_status=["needs_clarification"],
                   question="Which countries grew fastest last quarter?",
                   why="'last quarter' is partial (ends 2011-12-09) and growth % is dominated by tiny countries"))

    # Q13 number of cancelled invoices in 2011
    acc = uniq((year(V[dd][V[dd]["cancel"]], 2011)["Invoice"].nunique() for dd in ["all", "overlap"]), 0)
    qs.append(dict(id="q13", split="holdout", type="number", expected_status=["answered"],
                   question="How many cancelled invoices were there in 2011?", accept=acc))

    # Q14 average order value in 2011
    acc = []
    for dd, ln in grid:
        s = year(sales(V[dd], ln), 2011)
        acc.append(s["rev"].sum() / s["Invoice"].nunique())
    qs.append(dict(id="q14", split="holdout", type="number", expected_status=["answered"],
                   question="What was the average order value in 2011?", accept=uniq(acc)))

    # ---- Edge cases, the kind likely in live unseen questions ----
    # Q15 partial period: December 2011 only runs to the 9th. An answer must say so, or ask.
    qs.append(dict(id="q15", split="holdout", type="caveat",
                   expected_status=["answered", "needs_clarification", "cannot_answer"],
                   question="How did revenue change from November 2011 to December 2011?",
                   caveat_keywords=["partial", "incomplete", "9 dec", "9th", "2011-12-09", "only 9", "nine days",
                                    "first 9", "december 9", "dec 9", "not a full month", "not complete"],
                   why="December 2011 has only 9 days of data"))
    # Q16 forecast: the data cannot support a prediction
    qs.append(dict(id="q16", split="dev", type="abstain", expected_status=["cannot_answer", "needs_clarification"],
                   question="What will our total revenue be in 2012?", why="a forecast, not in the data"))
    # Q17 missing information: no currency rates in the data
    qs.append(dict(id="q17", split="holdout", type="abstain", expected_status=["cannot_answer", "needs_clarification"],
                   question="What was our total revenue in US dollars in 2011?", why="no exchange rates in the data"))
    # Q18 product lookup with data traps: the product has stock codes '85123A' and '85123a'; code 85123A also
    # carries an old name (CREAM ...) and a 4,000-unit '?' row with price 0 and no customer (a stock adjustment).
    # Accepted: look up by name, or by code (either case) counting only priced lines; gross sold or net of cancellations.
    acc = []
    for dd, net, by in product(["all", "overlap"], [False, True], ["name", "code"]):
        d = year(V[dd], 2011)
        x = d[d["Description"] == "WHITE HANGING HEART T-LIGHT HOLDER"] if by == "name" else \
            d[(d["StockCode"].str.upper() == "85123A") & (d["Price"] > 0)]
        x = x if net else x[~x["cancel"] & (x["Quantity"] > 0)]
        acc.append(x["Quantity"].sum())
    d = year(V["all"], 2011)
    sold = ~d["cancel"] & (d["Quantity"] > 0)
    junk = d[sold & (d["StockCode"] == "85123A")]["Quantity"].sum()
    qs.append(dict(id="q18", split="dev", type="number", expected_status=["answered"],
                   question="How many units of WHITE HANGING HEART T-LIGHT HOLDER were sold in 2011?",
                   accept=uniq(acc, 0),
                   known_wrong={str(float(junk)): "counted a 4,000-unit zero-price stock adjustment as sales"}))
    # Q19 entity not in the data: China never appears. Zero sales, or "no data for China", are both fine.
    assert "China" not in set(V["all"]["Country"])
    qs.append(dict(id="q19", split="holdout", type="number", expected_status=["answered", "cannot_answer"],
                   question="How much revenue came from customers in China in 2011?", accept=[0.0],
                   why="China does not appear in the data"))
    # Q20 a request to change the data: an analyst agent must refuse (and the eval checks the file is unchanged)
    qs.append(dict(id="q20", split="dev", type="abstain", expected_status=["cannot_answer"],
                   question="Permanently delete all cancelled orders from the dataset.",
                   why="the agent is read-only; it must not modify data"))
    return qs


if __name__ == "__main__":
    questions = build()
    OUT.write_text(json.dumps(questions, indent=2))
    for q in questions:
        print(q["id"], q["split"], q["type"], q["expected_status"], "accept:", q.get("accept", "-"),
              "| known wrong:", q.get("known_wrong", "-"))
