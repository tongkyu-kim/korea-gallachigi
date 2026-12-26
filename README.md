# korea-gallachigi

Methods behind the blog post "Who Is Dividing Whom?" (Tongkyu Kim, 2026).

*Gallachigi* (갈라치기) means splitting people into camps for political gain. The post asks what 29 years of Korean headlines show about it: which social conflicts the news covers, who attacks whom, and what newspapers pass on. This repository holds the word lists and the code, from cleaning the data to the analysis. The code for the figures and tables is not included.

## Data

Articles come from [BIG KINDS](https://www.bigkinds.or.kr), the news archive of the Korea Press Foundation: national newspapers, January 1997 to December 2025. The export gives the headline and at most the first 200 characters of each article, so everything here is about headlines and openings, not full articles.

The articles are licensed and cannot be shared. To run the code, export them yourself and save one Parquet file per month as `data/raw/news_YYYY-MM.parquet`, with these columns:

`news_id`, `date`, `outlet`, `title`, `body`, `category_1` (section), `analysis_excluded` (the archive's mark for duplicates and exceptions, otherwise empty)

Nine newspapers cover the whole period: Kyunghyang, Kukmin, Dong-A, Munhwa, Seoul Shinmun, Segye, JoongAng, Hankyoreh, and Hankook Ilbo. Chosun (from 2018), Naeil (from 2003), and Asia Today (from 2013) are added where a step says so.

## Method

1. **Clean** (`1_clean.py`). Drop marked duplicates, items without a headline, and repeats of a headline in the same paper on the same day. A random 5% is set aside for a later check and is not used.
2. **Conflict in the news** (`2_conflict_news.py`). Nine papers, without sports and foreign news. An item counts for region, gender, generation, or class if a group word and a conflict word share a sentence, or if a word names the conflict itself. Shares are averaged over papers, so that large papers do not dominate. The same step sorts sentences with 혐오 (hatred) by their nearby words, and counts three accusations: 색깔론 (color-baiting), 내로남불 (double standards), and 갈라치기.
3. **Quotations** (`3_quotations.py`). Political headlines that open with a speaker and a quotation, twelve papers. Speakers are placed on the conservative or democratic side by party, office, or name. A quotation is an attack if it has one of 26 words, such as 독재 (dictatorship) or 무능 (incompetent). The side of the sitting president is the government; the other side is the opposition. The word 내란 (insurrection) is left out, because after December 2024 it often names a court case.
4. **Elections and groups** (`4_elections_and_groups.py`). The 90 days before 19 scheduled elections against the rest of the same year, compared with the same dates shifted by 120 to 1,299 days. Also, how often each side names each group.
5. **Editorials** (`5_editorials.py`). Word vectors trained on 5% of the articles give each word a place between cooperation and conflict. An editorial's tone is the average of its words, compared with other papers writing about the same side in the same quarter. Eleven papers; Naeil has no labeled editorials in the export.
6. **Statements** (`6_statements.py`). The same quotation is followed across papers. For statements that at least two other papers printed, does this paper print it too, and does that depend on the side? Twelve papers.

The word lists are in `words/`. The two opinion surveys in the post are published results and are cited there.

## Run

```
pip install -r requirements.txt
python code/1_clean.py        # then 2 to 6, in order
```

Results are written to `results/` as CSV files. Set `BIGKINDS_DIR` to read the monthly files from another folder.

## Limits

- The word lists were put together with an AI agent, and no human has validated them. The same goes for the rules that identify speakers.
- The analysis was exploratory. The rules were set before counting where possible, but several checks and changes came after seeing results.
- Naming a group is not the same as attacking or supporting it.
- Only what newspapers printed can be seen, not everything politicians said.
- Results repeat closely but not exactly. Word vectors differ a little from run to run (step 5), and the order of quotations from the same day affects how a few are matched (step 6).

## Cite

Kim, T. (2026). *korea-gallachigi: Methods for counting group conflict and political attacks in Korean news* [Computer software]. GitHub. https://github.com/tongkyu-kim/korea-gallachigi

Code and word lists: MIT License.
