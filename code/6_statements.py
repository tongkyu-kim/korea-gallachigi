"""Step 6. Whose statements does each paper print? Uses the quotations of step 3.

Quotations are the same statement if they have the same speaker, fall within two days and share enough character pairs (Jaccard
0.3 or more). For each paper, only statements that at least two other papers printed count. The result is how much more likely the
paper is to print conservative than democratic ones (odds), relative to the average paper; 1 means no difference.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import DATA, WORKERS, save, side_in_power


def number_statements(q):
    q = q.assign(who=q.side + "|" + q.name.fillna(q.said_by.str.replace(r"\s", "", regex=True).str[:6])).sort_values(["who", "date"], kind="stable")
    pairs = [frozenset(t[i:i + 2] for i in range(len(t) - 1)) for t in q.quote.str.replace(r"[^\w]", "", regex=True)]
    day = pd.to_datetime(q.date).to_numpy().astype("datetime64[D]").astype(int)
    number, new, last, recent = [], 0, None, []
    for who, d, p in zip(q.who, day, pairs):
        recent = [x for x in recent if d - x[0] <= 1] if who == last else []
        last = who
        like, n = max(((len(p & x[1]) / max(1, len(p | x[1])), x[2]) for x in recent), default=(0, None))
        if like < .3:
            n, new = new, new + 1
            recent.append((d, p, n))
        number.append(n)
    return q.assign(statement=number)


def odds(t):
    """Odds of printing, conservative over democratic, divided by the average paper under the same side in power."""
    g = t.groupby(["power", "paper", "side"]).printed.agg(["sum", "size"]).unstack("side")
    p = (g["sum"] + .5) / (g["size"] + 1)
    x = np.log(p / (1 - p))
    x = (x.conservative - x.democratic).where(g["size"].min(axis=1) >= 40)
    return np.exp(x - x.groupby(level="power").transform("mean"))


def redraw(job):
    """Months redrawn within each presidency."""
    t, seed = job
    rng, by = np.random.default_rng(seed), dict(tuple(t.groupby("month")))
    return [odds(pd.concat([by[m] for u in t.groupby("president").month.unique() for m in rng.choice(u, len(u))])) for _ in range(50)]


if __name__ == "__main__":
    q = number_statements(pd.read_parquet(DATA / "quotations.parquet"))
    q["month"] = pd.to_datetime(q.date).dt.strftime("%Y-%m")
    s = q.groupby("statement").agg(side=("side", "first"), president=("president", "first"), date=("date", "first"), month=("month", "first"), papers=("paper", frozenset))
    s["power"] = s.date.map(side_in_power)
    s = s[s.papers.map(len) >= 2]
    print(f"{q.statement.nunique():,} statements, {len(s):,} in two or more papers")
    t = []
    for paper, m in q.groupby("paper").month:
        z = s[s.month.between(m.min(), m.max())]
        z = z.assign(paper=paper, printed=z.papers.map(lambda p: paper in p).astype(float))
        t.append(z[z.papers.map(len) - z.printed >= 2].drop(columns="papers"))
    t = pd.concat(t)
    with ProcessPoolExecutor(WORKERS) as pool:
        boot = pd.concat([x for b in pool.map(redraw, [(t, i) for i in range(6)]) for x in b], axis=1)
    r = odds(t).rename("conservative_over_democratic").to_frame()
    r["low"], r["high"] = boot.quantile(.025, axis=1), boot.quantile(.975, axis=1)
    save(r.dropna().reset_index(), "statements_printed")
