# Ciciban QA datasets

Question-answer datasets for vision-language models (VLMs) and LLMs, built from the Slovenian
children's magazine **Ciciban**: 7 volumes (1945-46, 1947-48, 1955-56, 1965-66, 1975-76,
1982-83, 1989-90), **1,418 pages**.

The pipeline has four steps:
1. Automatic annotation of every page with Gemini + SAM 3.
2. Joining pages that belong to the same work.
3. A train/test split that keeps those pages together.
4. 11 datasets (D1-D11) built from the same annotations.

Each dataset has a rules file in [`rules/`](rules/) with all details: exact rules, examples,
counts, what was left out and why, and how to rebuild it. This README is only the summary.

---

## 1. Annotation: Gemini + SAM 3

Script: [`pipeline/gemini_sam3_pipeline_4argon3.py`](pipeline/gemini_sam3_pipeline_4argon3.py),
with [`pipeline/sam3_tool.py`](pipeline/sam3_tool.py). Model: `gemini-4-argon`.

For each PDF page (rendered at 160 dpi):
1. **Gemini guides SAM 3 by tool calling.** Gemini looks at the page and calls the
   `segment_with_sam3` tool with short English prompts (for example "drawing", "girl", "dog",
   or the small pictures inside a rebus). SAM 3 returns boxes. Gemini sees an overlay of the
   boxes and can ask again, up to 3 rounds.
2. **Gemini reads the page.** It splits the page into **content blocks**, where one block is
   one independent work (story, poem, play, rebus, puzzle, ...). For each block it gives:
   `type`, `title`, `author`, `illustrator`, the full `text` in reading order, and which SAM
   boxes are its illustrations. A rebus is stored as `segments`: text pieces and pictures,
   each picture with the word it stands for.
3. Printed text that is not part of any work (page number, masthead, publisher) goes to
   `page_meta_text`.

Output, one JSONL per volume: [`out_argon_meta/out_<volume>/<volume>_dataset.jsonl`](out_argon_meta/).
Boxes are xyxy in pixels of the rendered page. The page images (`images/<volume>_page_<NNNN>.jpg`,
1.6 GB) are not in this repository.

The quality of the annotations (missed titles, wrong authors, wrong boxes) is evaluated
manually in a separate part of the paper. **The datasets use the annotations as they are; no
annotation was corrected by hand.**

## 2. Joining pages and merging types

Code: [`ciciban_chains.py`](ciciban_chains.py), used by all dataset scripts.

**Types.** Gemini used 37 different type names. We merged them into **9 types**:

| Type | Raw Gemini types inside |
|---|---|
| story | story, **article** (Gemini mixed article and story for the same texts), story_or_article, ... |
| poem | poem, song, poem_or_song, ... |
| puzzle | puzzle, crossword, riddle, puzzle_solution, ... |
| activity | activity, other_activity |
| rebus | rebus |
| letter | letter |
| comic | comic, comic_strip, cartoon |
| play | play |
| other | other, other_work, other_text, notice, joke, recipe, ... |

There is also a fix based on the title. A block typed other / letter / article whose title
clearly says what it is changes type:
- "Dragi …", "Spoštovani …", "… pismo" → letter
- "Križanka", "Rešitev", "Uganke", … → puzzle

See [`docs/story_vs_article_examples.txt`](docs/story_vs_article_examples.txt) for the
story/article check.

**Page links.** A work can continue on the next page. Gemini sees one page at a time, so the
continuation is an untitled block at the top of page n. That block is joined to the last
block of page n-1 only if **one of these holds**:
1. both blocks have the same Gemini type, or
2. they have the same type after merging, or
3. the sentence is cut in the middle over the page break (page n-1 ends without punctuation,
   page n starts in lowercase). This rule is not used when one side is a rebus.

Results: of the 301 candidate links, 245 are used (215 same type, 14 same after merging, 16
mid-sentence). The other 56 are treated as a new work without a title. The links were not
reviewed by hand: the rules decide.

**Pages with the same text go together.** In D2-D6 and D8-D11 a row gets *all* pages of the
work it is about. The first page has the title, then the continuation pages follow in order.
Prompts then say, for example, "Podane so 3 zaporedne strani."

## 3. Train / test split

Script: [`create_ciciban_master_ids_grouped.py`](create_ciciban_master_ids_grouped.py) →
[`split_grouped/`](split_grouped/) (made 2026-11-30, seed 42).

- The split is **made by page groups**, not by single pages, so a story spanning several
  pages never ends up half in train and half in test.
- The grouping is deliberately generous: a page joins the previous one if *any* of its blocks
  has no title. That makes the groups larger than the page links above, so every dataset row
  fits inside one group.
- 90 / 10 split: **1,276 train pages / 142 test pages**.
- Checked: **0 rows across the split** in every dataset.
- The datasets are stored unsplit in [`datasets/`](datasets/). To split one:

```bash
python split_dataset.py datasets/dataset3.jsonl   # -> dataset3_train.jsonl, dataset3_test.jsonl
```

## 4. Datasets

**Format.** JSONL in the conversation format:

```json
{"id": "...", "image_path": "images/1945-46_page_0003.jpg" | ["images/...", "images/..."],
 "conversations": [{"from": "human", "value": "<image>\n<prompt>"}, {"from": "gpt", "value": "<answer>"}]}
```

- Every row has one `<image>` tag per page.
- Boxes are normalized to 0-1 (`[x1, y1, x2, y2]`, 4 decimals), sorted top to bottom, then
  left to right.
- The prompts are in Slovenian.

**Common rules:**
- **Several prompt wordings.** Each dataset has 10-20 wordings of the question, plus
  variants of the page-count sentence and the answer-format sentence (seed 42). The model
  learns the task, not one sentence.
- **Rebus pictures are included** as illustrations (D1, D2, D6, D8-D10). In text answers the
  rebus is written out with the pictures read as words.
- **Missing values get one fixed sentence** instead of an empty answer:
  - "Ilustracija nima naslova."
  - "Besedilo nima naslova."
  - "Besedilo nima avtorja."
  - "Besedilo nima ilustratorja."
  - "Delo nima ilustracij."
  - "Delo nima besedila."
  - "Na strani ni naslovov."

| | Task (input → output) | Rows (train / test) | Pages per row | Notes |
|---|---|---|---|---|
| **D1** | page → boxes of all illustrations | 1,352 (1,216 / 136) | 1 | incl. rebus pictures; 66 pages without pictures left out |
| **D2** | illustration box → title of its work | 5,554 (5,102 / 452) | all pages of the work | 314 × "Ilustracija nima naslova." (incl. untitled rebuses) |
| **D3** | title → whole text | 2,642 (2,372 / 270) | all pages of the work | untitled works and works without text left out |
| **D4** | author → titles + texts of their works on the page | 1,954 (1,734 / 220) | page … last page of the works | untitled works → "Besedilo nima naslova."; works without author left out |
| **D5** | title → JSON {besedilo, avtor, ilustrator} | 2,642 (2,372 / 270) | as D3 | same rows as D3; missing author / illustrator → fixed sentence |
| **D6** | illustration box → JSON {naslov, avtor, ilustrator} | 5,554 (5,102 / 452) | as D2 | same rows as D2 |
| **D7** | page → list of all titles | 1,418 (1,276 / 142) | 1 | 150 pages → "Na strani ni naslovov." |
| **D8** | title → boxes of its illustrations | 2,683 (2,410 / 273) | all pages of the work | boxes with `stran` on multipage rows; 745 × "Delo nima ilustracij." |
| **D9** | all titles of the page (given) → their illustrations | 1,268 (1,135 / 133) | page … last page of the works | untitled works not included (they cannot be named in the prompt) |
| **D10** | connected pages → full extraction: per work naslov, avtor, ilustrator, besedilo, ilustracije | 1,173 (1,048 / 125) | the whole group of connected pages, no limit (max 19) | every page used once; a work over a page break is written once with its whole text |
| **D11** | title → type of the work (one of 9, list given in prompt) | 2,683 (2,410 / 273) | as D8 | zgodba, pesem, uganka, dejavnost, rebus, pismo, strip, dramska igra, drugo |

**More in the rules files.** Each dataset has [`rules/datasetN_rules.txt`](rules/) with:
- the task, with real examples
- how and when it was made (decisions in order)
- the exact rules
- all counts
- what was left out, with numbers
- known problems, and the command to rebuild it

## Rebuilding

Python 3.9+, standard library only for the dataset scripts. The pipeline needs `google-genai`,
`pymupdf`, `Pillow`, the SAM 3 package with a checkpoint, and `GEMINI_API_KEY`.

```bash
# from the repository root; page images expected in images/
python make_ciciban_d3.py --input out_argon_meta/out_*/*_dataset.jsonl --images-dir images --output datasets/dataset3.jsonl
```

The same command works for d1 … d11. Rebuilding gives identical files (checked for D3 and
D10).

## Repository layout

```
pipeline/            Gemini + SAM 3 annotation script (v3, the one used for the data)
out_argon_meta/      annotations, one JSONL per volume
ciciban_chains.py    shared code: page links, type merging, prompt sentences
make_ciciban_d1..d11.py   one script per dataset
create_ciciban_master_ids_grouped.py, split_grouped/   train/test split
split_dataset.py     writes datasetN_train.jsonl / datasetN_test.jsonl
datasets/            dataset1.jsonl … dataset11.jsonl (unsplit)
rules/               dataset1_rules.txt … dataset11_rules.txt
docs/                story vs. article examples
```
