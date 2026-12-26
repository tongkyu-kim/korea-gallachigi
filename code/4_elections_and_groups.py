"""Step 4. Which groups do politicians name before elections, and which side names whom? Uses the quotations of step 3.

Elections: the 90 days before each scheduled election against the rest of the same year. For comparison, all election
dates are moved together by every number of days from 120 to 1,299. Who names whom: a ratio of rates, with intervals from redrawn months.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import DATA, WORKERS, save, words

TOPICS = ["region", "gender", "center_periphery", "generation", "nationality", "labor", "class"]
rng = np.random.default_rng(0)


def change(named, total, days, elections):
    """Named per 1,000 quotations: before elections minus the rest of the year, weighted by quotations before elections."""
    near = np.zeros(len(days), bool)
    for e in elections:
        gap = (e - days).days
        near |= (gap >= 1) & (gap <= 90)
    num = den = 0
    for y in np.unique(days.year):
        a, b = near & (days.year == y), ~near & (days.year == y)
        if total[a].sum() > 100 and total[b].sum() > 100:
            num += total[a].sum() * (named[a].sum() / total[a].sum() - named[b].sum() / total[b].sum())
            den += total[a].sum()
    return 1000 * num / den


def against_shifts(job):
    name, usual, named, total, days = job
    elections = [pd.Timestamp(e["date"]) for e in words("dates")["elections"]]
    moved = [change(named, total, days, [e + pd.Timedelta(days=s) for e in elections]) for s in range(120, 1300)]
    return name, usual, change(named, total, days, elections), *np.quantile(moved, [.025, .975])


if __name__ == "__main__":
    q = pd.read_parquet(DATA / "quotations.parquet")
    q["date"] = pd.to_datetime(q.date)
    q["month"] = q.date.dt.strftime("%Y-%m")
    names = {t: q.groups.str.split(",").map(lambda g: t in g) for t in TOPICS}
    names["attack"] = q.attack

    total = q.groupby("date").size()
    days = pd.DatetimeIndex(total.index)
    jobs = [(k, 1000 * hit.mean(), hit.groupby(q.date).sum().reindex(total.index).to_numpy(float), total.to_numpy(), days) for k, hit in names.items()]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(against_shifts, jobs))
    save(pd.DataFrame(rows, columns=["named", "usual_per_1000", "change_before_elections", "shifted_low", "shifted_high"]), "before_elections")

    size = q.groupby(["month", "side"]).size().unstack(fill_value=0)
    draw = rng.integers(0, len(size), (2000, len(size)))
    rows = []
    for t in TOPICS:
        k = q[names[t]].groupby(["month", "side"]).size().unstack(fill_value=0).reindex(size.index, fill_value=0)
        d, c, nd, nc = (x.to_numpy(float) for x in (k.democratic, k.conservative, size.democratic, size.conservative))
        boot = (d[draw].sum(1) / nd[draw].sum(1)) / (c[draw].sum(1) / nc[draw].sum(1))
        rows.append((t, (d.sum() / nd.sum()) / (c.sum() / nc.sum()), *np.nanquantile(boot, [.025, .975])))
    save(pd.DataFrame(rows, columns=["group", "democratic_over_conservative", "low", "high"]), "who_names_whom")
