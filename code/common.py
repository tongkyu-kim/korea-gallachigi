"""Shared pieces: folders, text cleaning, word matching and dates."""
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("BIGKINDS_DIR", ROOT / "data/raw"))      # monthly files, news_YYYY-MM.parquet
DATA = Path(os.environ.get("WORK_DIR", ROOT / "data"))             # holds article text; never committed
CLEAN, RESULTS = DATA / "clean", ROOT / "results"
NINE = "경향신문 국민일보 동아일보 문화일보 서울신문 세계일보 중앙일보 한겨레 한국일보".split()      # in the archive for the whole period
WORKERS = int(os.environ.get("WORKERS", 6))

words = lru_cache(None)(lambda name: yaml.safe_load((ROOT / f"words/{name}.yaml").read_text("utf-8")))
SENTENCE = re.compile(r"(?<=[.!?。…])\s+|\n")
_dots, _hanja = re.compile("[\u318D\u30FB\u2022\u2027\u22C5\uFF65\u119E]"), re.compile("[\u4e00-\u9fff]+")


def normalize(s):
    """One form of Hangul, one kind of space and middle dot."""
    return re.sub(r"\s+", " ", _dots.sub("·", unicodedata.normalize("NFC", s or ""))).strip()


def prepare(s):
    """Normalized text with common hanja read as Hangul. 湖南 after 후난 is the Chinese province."""
    return _hanja.sub(lambda m: m[0] if m.string[:m.start()].endswith("후난(") else words("hanja").get(m[0], m[0]), normalize(s))


def _compile(terms, skip):
    """Longer strings are tried first and used up, so 비정규직 does not also count as 정규직."""
    def pattern(t):
        return rf"(?<![A-Za-z]){t}(?![A-Za-z])" if re.fullmatch("[A-Za-z]+", t) else re.escape(t).replace(r"\ ", " ?")
    parts = [(len(re.sub(r"\(.*?\)|\[.*?\]", "x", h)), f"(?:{h})") for h in skip]
    parts += [(len(t), f"(?P<t{i}>{pattern(t)})") for i, t in enumerate(terms)]
    return re.compile("|".join(p for _, p in sorted(parts, key=lambda x: -x[0])))


@lru_cache(None)
def group_patterns():
    """{topic: (pattern, kind of each term)}; the kind is a group name or 'conflict'."""
    out = {}
    for topic, d in words("groups").items():
        rows = [(g, t) for g, v in [*d["groups"].items(), ("conflict", d["conflict"])] for t in v]
        out[topic] = (_compile([t for _, t in rows], d["not"]), [g for g, _ in rows])
    return out


@lru_cache(None)
def conflict_patterns():
    return [_compile(d["terms"], d["not"]) for d in words("conflict").values()]


def groups_in(sentence, topics=None):
    """{topic: kinds of term found} for one prepared sentence."""
    out = {}
    for topic in topics or group_patterns():
        rx, kinds = group_patterns()[topic]
        if k := {kinds[int(m.lastgroup[1:])] for m in rx.finditer(sentence) if m.lastgroup}:
            out[topic] = k
    return out


def has_conflict_word(sentence):
    return any(m.lastgroup for rx in conflict_patterns() for m in rx.finditer(sentence))


def president(day):
    """The entry for the president in office on a normal day, otherwise None."""
    p = next((p for p in words("dates")["presidents"] if p["start"] <= day and (p["end"] is None or day <= p["end"])), None)
    return p if p and p["status"] == "normal" else None


def side_in_power(day):
    """The governing side on any day, also while powers are suspended."""
    return next((p["side"] for p in words("dates")["presidents"] if p["start"] <= day and (p["end"] is None or day <= p["end"])), None)


def clean_files():
    return sorted(CLEAN.glob("*.parquet"))


def save(table, name):
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"\n{name}\n{table.round(2).to_string(index=False, max_rows=40)}")
