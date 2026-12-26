"""Step 1. Clean the archive export, month by month.

Dropped: records that BIG KINDS marks as duplicates or exceptions, records without a headline, and repeats of the same
headline in the same paper on the same day. A random 5% is also set aside for a later check and is not used in any step.
"""
import re
from concurrent.futures import ProcessPoolExecutor

import duckdb
import pandas as pd

from common import CLEAN, RAW, WORKERS, normalize

BUCKET = "hash(outlet || '|' || cast(date as varchar) || '|' || coalesce(title, '')) % 200"      # a fixed random number from 0 to 199


def month(path):
    out = CLEAN / (re.search(r"\d{4}-\d{2}", path.stem)[0] + ".parquet")
    if out.exists():
        return
    con = duckdb.connect()
    con.execute("set threads=1")
    a = con.execute(f"""
        select news_id, date, outlet, title, coalesce(body, '') body, split_part(coalesce(category_1, ''), '>', 1) section, {BUCKET} bucket
        from read_parquet('{path.as_posix().replace("'", "''")}')
        where analysis_excluded is null and coalesce(title, '') <> '' and not ({BUCKET} between 20 and 29)
        qualify row_number() over (partition by outlet, date, title order by news_id) = 1""").df()
    a["title"], a["body"] = a.title.map(normalize), a.body.map(normalize)
    a["date"] = pd.to_datetime(a.date)
    a.to_parquet(out)


if __name__ == "__main__":
    CLEAN.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(RAW.glob("news_*.parquet")) if re.search(r"_(199[7-9]|20[01]\d|202[0-5])-\d{2}$", p.stem)]
    with ProcessPoolExecutor(WORKERS) as pool:
        list(pool.map(month, files))
    print(len(files), "months cleaned")
