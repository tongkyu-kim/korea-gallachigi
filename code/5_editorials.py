"""Step 5. Tone of staff editorials near each side.

Word vectors are trained on a random 5% of the articles. Each word gets a position on a line from cooperation words to conflict
words, and an editorial's tone is the mean of its words. Only editorials that name one side are used. Tone is compared with other
papers' editorials about the same side in the same quarter. A positive lean means harsher near democrats than near conservatives.
"""
import re
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from sys import intern

import numpy as np
import pandas as pd
from gensim.models import Word2Vec

from common import NINE, WORKERS, clean_files, prepare, save, words

LABEL = r"^\s*[\[<〈［(【]\s*(?:사설|社說|社 說|사 설)"
CONFLICT = "갈등 대립 충돌 반목 비난 혐오 차별 배제 적대 분노 역차별 증오".split()
HARMONY = "협력 화합 상생 연대 존중 포용 공존 통합 배려 신뢰 합의 지원".split()
TERMS = [("1998-03", "2003-01"), ("2003-03", "2008-01"), ("2008-03", "2013-01"), ("2013-03", "2016-11"), ("2017-06", "2022-04"), ("2022-06", "2024-11")]      # full months of six governments
PARTICLES = sorted("은 는 이 가 을 를 의 에 도 만 과 와 로 으로 에서 에게 까지 부터 보다 처럼 들 들은 들이 들을 들의 들과 들에게 들도 이나 나 라고 이라고 라는 이라는 라며 이라며 "
                   "에는 에도 에서는 에서도 에게는 만의 과의 와의 로서 으로서 로는 으로는 란 이란 인 이다 다 였다 이었다 까지도 만을 만이 마다 조차 든 이든 야 이며 며 하고".split(), key=len, reverse=True)


def stem(w):
    """A written word without its particle."""
    if re.fullmatch(r"[0-9]+[가-힣]?", w):
        return ""
    return next((w[:-len(p)] for p in PARTICLES if w.endswith(p) and len(w) - len(p) >= 2 and "가" <= w[-1] <= "힣"), w)


tokens = lambda s: " ".join(t for w in re.findall(r"[가-힣A-Za-z0-9]+", s) if len(t := stem(w)) > 1)
split = lambda s: [intern(w) for w in s.split()]      # each word is kept in memory once


@lru_cache(None)
def side_pattern():
    """Parties and politicians. Look-alikes, such as foreign parties, are used up first."""
    p = words("parties")
    terms = [(t, None) for t in p["parties"]["not"]] + [(t, s) for g in ("parties", "politicians") for s, v in p[g].items() if s != "not" for t in v]
    terms.sort(key=lambda x: -len(x[0]))
    return re.compile("|".join(f"(?P<p{i}>{re.escape(t)})" for i, (t, _) in enumerate(terms))), [s for _, s in terms]


def sides_named(text):
    rx, side = side_pattern()
    return {side[int(m.lastgroup[1:])] for m in rx.finditer(prepare(text))}


def month(path):
    """(tokens of the 5% sample, editorials with their tokens and the sides they name)"""
    a = pd.read_parquet(path)
    s = a[a.outlet.isin(NINE) & a.bucket.between(10, 19)]
    s = s[~(s.body.str[:80].duplicated() & (s.body.str.len() > 40))]      # the same opening printed twice
    e = a[a.title.str.contains(LABEL)]
    if not any(first <= path.stem <= last for first, last in TERMS):
        e = e[:0]
    text = e.title.str.replace(LABEL + r"[^\]>〉］)】]*[\]>〉］)】]", "", regex=True) + " " + e.body
    named = [sides_named(t) for t in text]
    e = pd.DataFrame({"outlet": e.outlet, "date": e.date, "tokens": [tokens(t) for t in text], "conservative": ["conservative" in n for n in named], "democratic": ["democratic" in n for n in named]})
    return [tokens(t) for t in s.title + " " + s.body], e


if __name__ == "__main__":
    with ProcessPoolExecutor(WORKERS) as pool:
        r = list(pool.map(month, clean_files()))
    v = Word2Vec([split(d) for docs, _ in r for d in docs], sg=0, vector_size=150, window=5, min_count=30, epochs=3, negative=5, seed=1, workers=WORKERS).wv
    unit = v.get_normed_vectors()
    line = np.mean([unit[v.key_to_index[w]] for w in CONFLICT if w in v], axis=0) - np.mean([unit[v.key_to_index[w]] for w in HARMONY if w in v], axis=0)
    score = dict(zip(v.index_to_key, unit @ (line / np.linalg.norm(line))))

    e = pd.concat([x for _, x in r if len(x)], ignore_index=True)
    e["tone"] = [np.mean([score[w] for w in ws if w in score] or [np.nan]) for ws in e.tokens.map(split)]
    e["tone"] /= e.tone.std()
    e["quarter"] = e.date.dt.to_period("Q").astype(str)
    e = e[e.conservative ^ e.democratic].copy()
    e["relative"] = e.tone - e.groupby(["quarter", "democratic"]).tone.transform("mean")
    rng, rows = np.random.default_rng(0), []
    for paper, x in e.groupby("outlet"):                # quarters are redrawn for the interval
        q = x.groupby(["quarter", "democratic"]).relative.agg(["sum", "count"]).unstack(fill_value=0)
        s, n = q["sum"].to_numpy(float), q["count"].to_numpy(float)
        lean = lambda k: (lambda m: m[..., 1] - m[..., 0])(s[k].sum(-2) / n[k].sum(-2))
        rows.append((paper, len(x), lean(np.arange(len(s))), *np.quantile(lean(rng.integers(0, len(s), (2000, len(s)))), [.025, .975])))
    save(pd.DataFrame(rows, columns=["paper", "editorials", "lean", "low", "high"]).sort_values("lean"), "editorial_tone")
