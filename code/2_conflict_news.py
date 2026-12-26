"""Step 2. Conflict in the news: groups beside conflict words, the uses of 혐오, and three accusations.

Nine papers, without sports and foreign news. An item counts for a topic if one sentence holds a group word and a conflict word,
or a word that names the conflict itself, such as 지역감정. Yearly shares are computed per paper, then averaged over papers.
"""
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from common import NINE, SENTENCE, WORKERS, clean_files, groups_in, has_conflict_word, prepare, president, save, words

TOPICS = ["region", "gender", "generation", "class"]
ACCUSATIONS = {"색깔론": "색깔론", "내로남불": "내로남불", "갈라치기": "갈라 ?치"}
H = "혐오"
# Read in order; the first match decides. A sentence that fits nothing stays "not sorted".
USES = [(k, re.compile(v)) for k, v in [
    ("disgust or unwanted facility", rf"혐오 ?(?:시설|식품|감|스러|동물|물질|업종|곤충|해충|음식|사진|광고|그림|성 )|{H}감을|경고 ?그림|님비|화장장|납골"),
    ("self or abstract dislike", rf"자기 ?{H}|인간 ?{H}|정치 ?{H}|정치에 대한 ?{H}|결혼 ?{H}|기업 ?{H}|권력 ?{H}"),
    ("crime report", rf"(?:{H}|증오) ?범죄|{H}[^.]{{0,20}}(?:총격|총기|흉기|폭행|살해|테러|공격|습격)|(?:총격|흉기|폭행|살해|테러|습격)[^.]{{0,20}}{H}"),
    ("political accusation", rf"{H}[^.]{{0,14}}(?:정치|조장|부추기|부추긴|선동|이용|장사|팔이|갈라 ?치|편 ?가르|앞세|편승)|(?:갈라 ?치기|편 ?가르기|선동|분열)[^.]{{0,14}}{H}"),
    ("rule or prevention", rf"{H}[^.]{{0,16}}(?:금지|규제|처벌|방지|예방|근절|대응|차단|삭제|가이드라인|법안|조례|교육|제재|모니터링|신고)|차별금지법"),
    ("criticism or protest", rf"{H}[^.]{{0,20}}(?:멈추|멈춰|중단|규탄|반대|비판|안 된다|말아야|맞서|넘어|거부|사과|우려|철폐|없는|그만|저항|지적)|(?:반대|규탄|철폐|추방)[^.]{{0,8}}{H}"),
    ("victims", rf"{H}[^.]{{0,14}}(?:피해|시달|상처|고통|표적|대상이|노출|두려)|(?:피해|표적)[^.]{{0,8}}{H}"),
    ("dispute over a remark or work", rf"{H}[^.]{{0,8}}(?:논란|시비|의혹|파문)|{H} ?(?:발언|표현|댓글|콘텐츠|게시물|글|방송|문구|단어)"),
    ("research, survey or book", rf"{H}[^.]{{0,20}}(?:조사|연구|보고서|설문|통계|토론회|세미나|학술|논문|저자|책|강연|다큐)|(?:조사|연구|보고서|설문|토론회|저자)[^.]{{0,16}}{H}")]]
_terms = {t for k in TOPICS for v in [*words("groups")[k]["groups"].values(), words("groups")[k]["conflict"]] for t in v} | set(words("hanja"))
QUICK = "|".join(re.escape(t).replace(r"\ ", " ?") for t in sorted(_terms))      # skips items that cannot match


def month(path):
    a = pd.read_parquet(path)
    a = a[a.outlet.isin(NINE) & ~a.section.isin(["스포츠", "국제"])]
    year, items = int(path.stem[:4]), a.outlet.value_counts().to_dict()
    text = a.title + "\n" + a.body
    found, uses = Counter(), Counter()
    k = text.str.contains(QUICK)
    for paper, title, body in zip(a.outlet[k], a.title[k], a.body[k]):
        hit = set()
        for s in [prepare(title), *SENTENCE.split(prepare(body))]:
            g = groups_in(s, TOPICS)
            if g:
                c = has_conflict_word(s)
                hit |= {t for t, v in g.items() if "conflict" in v or c}
        found.update((paper, t) for t in hit)
    for t in text[text.str.contains(H)]:
        title, body = t.split("\n", 1)
        uses.update(next((k for k, rx in USES if rx.search(s)), "not sorted") for s in [title, *SENTENCE.split(body)] if H in s)
    # accusations are compared by president, so only whole months under one president count
    days = pd.date_range(path.stem + "-01", periods=pd.Period(path.stem).days_in_month).date
    p = {(president(d) or {}).get("name") for d in days}
    gov = p.pop() if len(p) == 1 else None
    acc = {w: int(text.str.contains(rx).sum()) for w, rx in ACCUSATIONS.items()}
    return year, items, found, uses, gov, len(a), acc


if __name__ == "__main__":
    with ProcessPoolExecutor(WORKERS) as pool:
        r = list(pool.map(month, clean_files()))
    n = pd.DataFrame([(y, p, k) for y, items, *_ in r for p, k in items.items()], columns=["year", "paper", "items"]).groupby(["year", "paper"])["items"].sum()
    h = pd.DataFrame([(y, p, t, k) for y, _, f, *_ in r for (p, t), k in f.items()], columns=["year", "paper", "topic", "hits"])
    h = h.groupby(["topic", "year", "paper"]).hits.sum().unstack("topic", fill_value=0).reindex(n.index, fill_value=0)
    save((1e5 * h.div(n, axis=0)).groupby("year").mean().reset_index(), "conflict_news_per_100k")

    span = [(1997, 2002), (2003, 2008), (2009, 2014), (2015, 2018), (2019, 2021), (2022, 2025)]
    u = pd.DataFrame([(next(f"{a}-{b}" for a, b in span if a <= y <= b), k, c) for y, _, _, uses, *_ in r for k, c in uses.items()], columns=["years", "use", "n"])
    u = u.groupby(["years", "use"]).n.sum().unstack(fill_value=0)
    save(u.div(u.sum(axis=1), axis=0).mul(100).reset_index(), "hatred_word_uses_percent")

    g = pd.DataFrame([{"president": gov, "items": k, **acc} for *_, gov, k, acc in r if gov]).groupby("president", sort=False).sum()
    save(g[list(ACCUSATIONS)].div(g["items"], axis=0).mul(1e5).reset_index(), "accusations_per_100k")
