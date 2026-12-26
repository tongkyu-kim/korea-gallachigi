"""Step 3. Who is quoted in political headlines, and how often do they attack?

A headline counts if it opens with a speaker followed by a quotation, as in: Speaker "words". Only the first quotation is read,
because a second one is often the other side answering. The side comes from party names, from labels for the office or the
opposition (靑, 與, 野) by date, and from politicians' names. Names are learned from "party + name + title" in the articles.
Days with an acting or suspended president are left out.
"""
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import NINE, DATA, WORKERS, clean_files, groups_in, prepare, president, save, side_in_power, words

QUOTES = DATA / "quotations.parquet"
ATTACK = re.compile("독재|폭거|폭정|탄압|심판|망국|매국|친일|종북|적폐|농단|거짓|위선|파렴치|후안무치|무능|참사|사기|협박|야합|꼼수|내로남불|방탄|막말|궤변|망언")
NOT_ATTACK = re.compile("심판관|심판원|사기[가를]? ?(?:진작|충천|저하|높)|행정심판|헌법심판|탄핵심판")
W = words("parties")
PARTY = {p: s for s in ("conservative", "democratic", "left", "other") for p in W["parties"][s] + W["short"][s]}
RULING, OPPOSITION = {"與", "여", "여당", "靑", "청와대", "靑관계자", "대통령실", "당정청", "용산"}, {"野", "야", "야당", "제1야당"}
CALLED = {"MB": "이명박", "DJ": "김대중", "YS": "김영삼", "昌": "이회창"}
SURNAME = {"文": "문재인", "尹": "윤석열", "盧": "노무현", "朴": "박근혜"}
TITLE = r"(?:신임 |전 |前 |현 )?(?:대통령|총리|의원|대표|원내대표|총재|대변인|후보|최고위원|사무총장|정책위의장|비대위원장|위원장|시장|지사|당선인|당선자|총장|장관)"
HEADLINE = re.compile(r"^(?:[\[【<(〈《「][^\]】>)〉》」]{1,20}[\]】>)〉》」]\s*)*([^\"“”‘’'\[\]<>]{1,24}?)\s*[,:;·…\-]*\s*[\"“”]([^\"“”]{4,})")
MEMBER = re.compile("(" + "|".join(sorted((re.escape(p) for p in PARTY if len(p) > 2), key=len, reverse=True)) + r")\s?(?:소속 )?([가-힣]{2,4})\s?" + TITLE)
NOT_NAMES = set("소속 출신 신임 현역 전직 여성 비례 초선 재선 중진 원내 당시 대선 서울 경기 부산 수석 공동 상임 임시 지역 최고 선임 원외".split())


def politics(path):
    a = pd.read_parquet(path, columns=["date", "outlet", "title", "body", "section"])
    return a[a.section == "정치"]


def members(path):
    a = politics(path)
    return int(path.stem[:4]), Counter((n, PARTY[p]) for t in a.title + " " + a.body for p, n in MEMBER.findall(t))


def learn(pool):
    """{(name, year): side}: seen at least 5 times within a year either way, at least 90% with one side."""
    n = {}
    for year, c in pool.map(members, clean_files()):
        n.setdefault(year, Counter()).update(c)
    out = {}
    for y in n:
        c = sum((n.get(k, Counter()) for k in (y - 1, y, y + 1)), Counter())
        total = Counter()
        for (name, _), k in c.items():
            total[name] += k
        out |= {(name, y): s for (name, s), k in c.items() if name not in NOT_NAMES and total[name] >= 5 and k / total[name] >= .9}
    return out


def speaker(said_by, day, people):
    """(side, name) from the words before the quotation; None if unclear."""
    w = re.split(r"[\s,·…:]+", said_by)
    first, last, gov = w[0], w[-1], side_in_power(day)
    opp = "democratic" if gov == "conservative" else "conservative"
    known = lambda n: people.get((n, day.year))
    if len(w) > 1 and (last in OPPOSITION or last in RULING or (last in PARTY and first not in PARTY)):      # the word next to the quotation speaks
        return (gov if last in RULING else opp if last in OPPOSITION else PARTY[last]), None
    if "장관" in said_by and "전 장관" not in said_by:
        return gov, None
    if re.fullmatch(r"[文尹李朴盧金]\s?(?:대통령|정부)?", first) or "대통령" in said_by[:9]:
        now = president(day)["name"]
        name = SURNAME.get(first[0])
        if "전 대통령" in said_by or "前" in said_by:
            return None, None
        if "대통령" in said_by:
            foreign = re.search("부시|클린턴|오바마|트럼프|바이든|푸틴|중국|미국|러시아|대통령 ?(?:후보|선거)", said_by)
            return (None, None) if foreign else (gov, now)
        if (name and name == now) or (first == "李" and now in ("이명박", "이재명")):
            return gov, now
        if first == "尹" and "2021-07" <= f"{day:%Y-%m}" < "2022-05":
            return "conservative", "윤석열"
        return (known(name), name) if name and known(name) else (None, None)
    if first in CALLED:
        return known(CALLED[first]), CALLED[first]
    if first in RULING or first.startswith("靑"):
        return gov, None
    if first in OPPOSITION:
        return opp, None
    for k, x in enumerate(w[:3]):
        x = re.sub(r"(?:의원|대표|후보|총리|총재|은|는|이|가)$", "", x) if len(x) > 3 else x
        if x in PARTY:
            return PARTY[x], next((v for v in w[k + 1:k + 3] if known(v)), None)
        if known(x):
            return known(x), x
    return None, None


def quotations(job):
    path, people = job
    a, out = politics(path), []
    for day, paper, title in zip(a.date.dt.date, a.outlet, a.title):
        m, p = HEADLINE.match(title), president(day)
        if not m or not p:
            continue
        said_by, quote = m[1].strip(), m[2].strip()
        side, name = speaker(said_by, day, people)
        if side in ("conservative", "democratic"):
            role = "government" if side == side_in_power(day) else "opposition"
            groups = ",".join(sorted(set(groups_in(prepare(quote))) - {"ideology"}))
            out.append((day, paper, p["name"], side, role, name, said_by, quote, bool(ATTACK.search(NOT_ATTACK.sub(" ", quote))), groups))
    return pd.DataFrame(out, columns=["date", "paper", "president", "side", "role", "name", "said_by", "quote", "attack", "groups"])


if __name__ == "__main__":
    with ProcessPoolExecutor(WORKERS) as pool:
        people = learn(pool)
        q = pd.concat(pool.map(quotations, [(f, people) for f in clean_files()]), ignore_index=True)
    q.to_parquet(QUOTES)
    year = pd.to_datetime(q.date).dt.year.rename("year")
    rate = lambda by, z: z.groupby(by, sort=False).attack.agg(quotations="size", attack_percent=lambda x: 100 * x.mean()).reset_index()
    save(rate(["president", "role"], q), "attacks_by_president")
    nine = q.paper.isin(NINE)
    save(rate([year[nine], "role"], q[nine]), "attacks_by_year")

    # the same politicians in government and in opposition, with at least 50 quotations in each role
    p = q[q.name.notna() & ~q.said_by.str.contains("대통령|靑|청와대")].groupby(["name", "side", "role"]).attack.agg(["mean", "size"]).unstack()
    p = p[p["size"].min(axis=1, skipna=False) >= 50]
    d = 100 * (p["mean", "opposition"] - p["mean", "government"]).to_numpy()
    lo, hi = np.quantile([np.random.default_rng(i).choice(d, len(d)).mean() for i in range(5000)], [.025, .975])
    save(pd.DataFrame({"politicians": [len(d)], "attack_more_in_opposition": [(d > 0).sum()], "mean_change": [d.mean()], "low": [lo], "high": [hi]}), "same_politicians")
