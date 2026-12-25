#!/usr/bin/env python3
"""Shared page-linking for Ciciban datasets (works that continue over several pages).

A LINK connects two consecutive pages of the same release:
    last block of page n-1  -->  first block of page n
and exists when the first block of page n has no title (title == null), i.e. the
annotation says the text continues from the previous page.

Link status:
    strict = accepted by default, when
               - both blocks have the same 'type', or
               - the same type after merging spellings and fixing labels by title
                 (norm_type: ~37 annotation types -> 10), or
               - the sentence clearly continues over the page break, whatever
                 the types, except a rebus next to another type
                 (continues_mid_sentence)
    weak   = types differ (often a new work whose title the annotation missed,
             but sometimes a real continuation)   -> accepted only if approved

Approval: the review page (run this file as a script) shows every link; mark OK /
Wrong, export -> page_links_decisions.json, and pass it to the dataset scripts
with --approved. With a decisions file, a link is used only if marked "ok".

Used by make_ciciban_d2.py (illustration -> title: walk BACK to the title) and
make_ciciban_d3.py (title -> text: walk FORWARD over the continuation pages).

Build the review page (run from /work/home/matejm/IJS/ciciban):
  python ciciban_chains.py \
    --input out_argon_meta/out_*/*_dataset.jsonl \
    --images-dir images \
    --review-html review_page_links.html

Python 3.9+, standard library only.
"""

import argparse
import html
import json
import re
from pathlib import Path

PAGE_ID_PATTERN = re.compile(r"^(\d{4}-\d{2})_page_(\d+)$")


def clean_title(title):
    if title is None:
        return None
    text = " ".join(str(title).split()).strip()
    return text or None


def blocks_of(page):
    return [b for b in page.get("content_blocks") or [] if isinstance(b, dict)]


def is_rebus(block):
    return bool(block.get("segments")) and not (block.get("text") or "").strip()


def rebus_text(block, style="plain"):
    """Rebuild a rebus text from its segments; each picture becomes its label.

    style="brackets": picture words in [square brackets]  ->  V [Ljubljani] ŽIVI [deček]
    style="plain":    picture words read as normal words   ->  V LJUBLJANI ŽIVI DEČEK
                      (labels written in capitals when the rebus text is in capitals)
    Pictures without a label (decorative header drawings) are left out.

    Spacing: if the block's text segments carry their own edge spaces ("NA ", " BLIZU "),
    segments are concatenated as they are, so a picture inside a word stays inside it
    (MA + [tiček]); otherwise segments are joined with single spaces.
    """
    segments = [s for s in block.get("segments") or [] if isinstance(s, dict)]
    texts = [s.get("text") or "" for s in segments if s.get("type") == "text"]
    explicit = any(t != t.strip(" ") for t in texts)
    letters = [ch for t in texts for ch in t if ch.isalpha()]
    all_caps = bool(letters) and sum(ch.isupper() for ch in letters) >= 0.9 * len(letters)
    pieces = []   # (kind, text)
    for s in segments:
        if s.get("type") == "text":
            piece = s.get("text") or ""
        elif s.get("type") == "image" and (s.get("label") or "").strip():
            label = " ".join(s["label"].split())
            if style == "brackets":
                piece = f"[{label}]"
            else:
                piece = label.upper() if all_caps else label
        else:
            continue
        piece = piece if explicit else piece.strip(" ")
        if piece:
            pieces.append((s["type"], piece))
    if not explicit:
        text = " ".join(p for _, p in pieces)
    else:
        # Concatenate as given, but separate two pictures, a picture followed by a
        # word, and punctuation followed by a picture. Text directly followed by a
        # picture stays glued (picture inside a word: MA[tiček]).
        text = ""
        prev_kind = None
        for kind, piece in pieces:
            if text and not text[-1].isspace() and not piece[0].isspace():
                if ((prev_kind == "image" and kind == "image")
                        or (prev_kind == "image" and piece[0].isalnum())
                        or (prev_kind == "text" and kind == "image" and text[-1] in ".,!?:;)“”\"")):
                    text += " "
            text += piece
            prev_kind = kind
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +([,.!?:;])", r"\1", text)        # no space before punctuation
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def block_text(block, rebus_style="plain"):
    """Text of a block; for a rebus, rebuilt from its segments (rebus_style=None: no text)."""
    if is_rebus(block):
        return rebus_text(block, rebus_style) if rebus_style else ""
    return (block.get("text") or "").strip()


def page_image_name(volume, number):
    return f"{volume}_page_{number:04d}.jpg"


def load_pages(inputs, stats=None, warn=print):
    """Read annotation JSONL files -> {(volume, number): page}. First occurrence wins."""
    pages = {}
    count = (lambda key: stats.__setitem__(key, stats[key] + 1)) if stats is not None else (lambda key: None)
    for input_path in inputs:
        if not input_path.is_file():
            raise FileNotFoundError(f"Input JSONL missing: {input_path}")
        with input_path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    page = json.loads(line)
                except json.JSONDecodeError as exc:
                    count("invalid_json")
                    warn(f"WARN {input_path}:{line_no}: invalid JSON: {exc}")
                    continue
                if not isinstance(page, dict):
                    count("invalid_page_records")
                    continue
                count("pages_read")
                match = PAGE_ID_PATTERN.fullmatch(str(page.get("page_id")))
                if match is None:
                    count("bad_page_ids")
                    warn(f"WARN: unrecognized page_id {page.get('page_id')!r}")
                    continue
                key = (match.group(1), int(match.group(2)))
                if key in pages:
                    count("duplicate_pages")
                    warn(f"WARN: duplicate page_id {page['page_id']}, skipping")
                    continue
                pages[key] = page
    return pages


# --- Block types -------------------------------------------------------------
# The annotation uses ~37 type names, many of them spellings of the same type and
# used inconsistently (letters and crosswords are often just "other"). For page
# linking they are reduced to 9 types: story (incl. article), poem, puzzle,
# activity, rebus, letter, comic, play, other.
TYPE_SYNONYMS = {
    "story_continuation": "story", "story_or_article": "story",
    "song": "poem", "poem_or_song": "poem", "riddle_poem": "poem", "poem_activity": "poem",
    "crossword": "puzzle", "crossword_puzzle": "puzzle", "crossword_or_puzzle": "puzzle",
    "riddle": "puzzle", "riddles": "puzzle", "puzzle_solution": "puzzle", "puzzle_solutions": "puzzle",
    "comic_strip": "comic", "cartoon": "comic",
    "article": "story",   # non-fiction: Gemini mixes article/story for the same text
    "other_activity": "activity",
    "other_text": "other", "other_work": "other", "other_work_or_activity": "other",
    "notice": "other", "commemorative_notice": "other", "section": "other", "joke": "other",
    "recipe": "other", "illustration": "other", "advertisement": "other", "table_of_contents": "other",
}
# A block typed other / article / letter whose TITLE clearly says what it is.
TITLE_TYPES = [
    ("letter", re.compile(r"^(drag[aiieo]?|spoštovan\w*)\b|pismo", re.IGNORECASE)),
    ("puzzle", re.compile(r"križank|rešit|ugank|zagonet|številnic", re.IGNORECASE)),
]


def norm_type(block):
    """Block type reduced to one of the 9 types above (unknown types pass through)."""
    kind = TYPE_SYNONYMS.get(block.get("type"), block.get("type"))
    if kind in ("other", "letter") or block.get("type") == "article":
        title = clean_title(block.get("title")) or ""
        for new, pattern in TITLE_TYPES:
            if pattern.search(title):
                return new
    return kind


def continues_mid_sentence(prev_text, next_text):
    """True if the text clearly runs on over the page break (sentence not finished):
    page n-1 ends with a letter, comma or hyphen, and page n starts with a lowercase letter;
    or, in ALL-CAPS text, the last line of page n-1 is a sentence of 3+ words ending with
    a letter and page n starts with a capital letter."""
    a, b = (prev_text or "").rstrip(), (next_text or "").lstrip()
    if not a or not b:
        return False
    if (a[-1].isalpha() or a[-1] in ",-") and b[0].islower():
        return True
    last_line = a.splitlines()[-1].strip()
    return (a[-1].isalpha() and last_line.isupper() and len(last_line.split()) >= 3
            and b[0].isupper() and b[:20].isupper())


def link_status(last, first):
    """strict (accepted by default) / weak, and the reason."""
    if last.get("type") == first.get("type"):
        return "strict", "same type"
    if norm_type(last) == norm_type(first):
        return "strict", "same type after merging"
    # Not for a rebus next to another type: in the checked cases (e.g. untitled
    # rebuses after a song or story) it was always a new work.
    if "rebus" not in (norm_type(last), norm_type(first)) and continues_mid_sentence(
            block_text(last), block_text(first)):
        return "strict", "sentence continues"
    return "weak", "different type"


class PageLinks:
    """All links between consecutive pages, plus walking back / forward over them."""

    def __init__(self, pages, decisions=None):
        self.pages = pages
        self.decisions = decisions      # None -> strict links only; dict -> links marked "ok"
        self.back = {}                  # (volume, n)   -> link ending on page n
        self.forward = {}               # (volume, n-1) -> link starting on page n-1
        for (volume, number), page in sorted(pages.items()):
            blocks = blocks_of(page)
            prev = pages.get((volume, number - 1))
            if not blocks or clean_title(blocks[0].get("title")) or prev is None or not blocks_of(prev):
                continue
            prev_blocks = blocks_of(prev)
            first, last = blocks[0], prev_blocks[-1]
            status, reason = link_status(last, first)
            link = {
                "id": f"{page['page_id']}_block_{first.get('id', 0)}",
                "volume": volume, "number": number,
                "prev_block": last, "block": first,
                "types": [last.get("type"), first.get("type")],
                "status": status, "reason": reason,
            }
            self.back[(volume, number)] = link
            self.forward[(volume, number - 1)] = link

    def accepted(self, link):
        if self.decisions is None:
            return link["status"] == "strict"
        return self.decisions.get(link["id"]) == "ok"

    def resolve_back(self, volume, number, max_pages, accept_all=False):
        """Untitled FIRST block of page `number` -> (title block, [page numbers]) or (None, reason).
        max_pages=0/None: no limit."""
        chain = [number]
        n = number
        while True:
            link = self.back.get((volume, n))
            if link is None:
                return None, "no_link"
            if not accept_all and not self.accepted(link):
                return None, f"link_{link['status']}_not_accepted"
            n -= 1
            chain.insert(0, n)
            if max_pages and len(chain) > max_pages:
                return None, "too_many_pages"
            source = link["prev_block"]
            if clean_title(source.get("title")):
                return (source, chain), None
            if len(blocks_of(self.pages[(volume, n)])) != 1:
                return None, "no_title_found"

    def follow_forward(self, volume, number, block, max_pages):
        """Titled block on page `number` -> ([(page number, continuation block), ...], None)
        or (None, "too_many_pages") if the work continues past max_pages."""
        parts = []
        n, current = number, block
        while True:
            page_blocks = blocks_of(self.pages[(volume, n)])
            if current is not page_blocks[-1]:
                return parts, None          # work ends on this page
            link = self.forward.get((volume, n))
            if link is None or not self.accepted(link):
                return parts, None
            if max_pages and len(parts) + 2 > max_pages:
                return None, "too_many_pages"
            n += 1
            current = link["block"]
            parts.append((n, current))


def main():
    from make_ciciban_d1 import normalize_box

    ap = argparse.ArgumentParser(description="Build the review page for Ciciban page links")
    ap.add_argument("--input", nargs="+", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, default=Path("images"))
    ap.add_argument("--review-html", type=Path, default=Path("review_page_links.html"))
    args = ap.parse_args()

    pages = load_pages(args.input)
    links = PageLinks(pages)
    try:
        rel = args.images_dir.resolve().relative_to(args.review_html.resolve().parent)
    except ValueError:
        rel = args.images_dir.resolve()
    e = html.escape

    cards = []
    ordered = sorted(links.back.values(), key=lambda l: (l["status"] != "weak", l["id"]))
    for link in ordered:
        volume, number = link["volume"], link["number"]
        page = pages[(volume, number)]
        found, _ = links.resolve_back(volume, number, max_pages=50, accept_all=True)
        title = clean_title(found[0].get("title")) if found else None
        w, h = page.get("image_width") or 1, page.get("image_height") or 1
        boxes = [normalize_box(d.get("box_2d"), w, h) for d in link["block"].get("images") or []
                 if isinstance(d, dict)]
        overlay = "".join(
            f'<div class="box" style="left:{b[0]*100}%;top:{b[1]*100}%;'
            f'width:{(b[2]-b[0])*100}%;height:{(b[3]-b[1])*100}%"></div>' for b in boxes if b)
        figs = ""
        for i, n in enumerate((number - 1, number)):
            name = page_image_name(volume, n)
            figs += (f'<figure><div class="pg"><img loading="lazy" src="{e(str(rel / name))}">'
                     f'{overlay if i == 1 else ""}</div><figcaption>{e(name)}</figcaption></figure>')
        n_imgs = sum(1 for b in boxes if b)
        cards.append(f"""
<section class="card {link['status']}" data-id="{e(link['id'])}">
  <header><span class="tag">{link['status']}</span><b>{e(link['id'])}</b>
    <span class="meta">tipi: {e(' → '.join(str(t) for t in link['types']))} · {n_imgs} ilustracij</span></header>
  <p class="title">Se nadaljuje delo: <b>{e(title or '(naslov ni najden)')}</b></p>
  <div class="pages">{figs}</div>
  <div class="texts">
    <div><small>konec prejšnje strani</small><p>…{e((link['prev_block'].get('text') or '')[-250:])}</p></div>
    <div><small>začetek te strani</small><p>{e((link['block'].get('text') or '')[:250])}…</p></div>
  </div>
  <div class="btns"><button data-v="ok">✓ OK (nadaljevanje)</button><button data-v="wrong">✗ Wrong (novo delo)</button></div>
</section>""")

    doc = f"""<!DOCTYPE html>
<html lang="sl"><head><meta charset="utf-8"><title>Review Ciciban page links</title>
<style>
body{{font:14px system-ui,sans-serif;margin:0;background:#f4f4f2;color:#222}}
#bar{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:10px 16px;display:flex;gap:16px;align-items:center;z-index:5;flex-wrap:wrap}}
.card{{background:#fff;margin:16px;padding:12px 16px;border-radius:8px;border-left:6px solid #999}}
.card.strict{{border-left-color:#2a7}} .card.weak{{border-left-color:#d80}}
.card.ok{{background:#e9f7ee}} .card.wrong{{background:#fbe9e9}}
.tag{{font-size:12px;text-transform:uppercase;padding:2px 6px;border-radius:4px;background:#eee;margin-right:8px}}
.meta{{color:#666;margin-left:10px}} .title{{font-size:16px}}
.pages{{display:flex;gap:12px;overflow-x:auto}} figure{{margin:0}}
.pg{{position:relative;display:inline-block}} .pg img{{height:420px;display:block}}
.box{{position:absolute;border:3px solid #e0218a;box-sizing:border-box}}
figcaption{{font-size:12px;color:#666}}
.texts{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} .texts p{{margin:4px 0;font-family:Georgia,serif}}
.btns button{{font-size:15px;padding:6px 16px;margin-right:8px;cursor:pointer}}
</style></head><body>
<div id="bar"><b>Ciciban page links</b><span id="count"></span>
<label><input type="checkbox" id="hide"> skrij že odločene</label>
<button id="export">Export decisions</button>
<label>uvozi: <input type="file" id="imp" accept=".json"></label>
<span style="color:#666">shrani kot page_links_decisions.json → --approved</span></div>
<p style="margin:16px">Vsaka kartica = ena povezava: ali se prvi blok desne strani nadaljuje iz zadnjega bloka leve strani?
Weak (oranžne) najprej: tipi se razlikujejo. Strict (zelene) se brez odločitev uporabijo privzeto.
Rožnati okvirji = ilustracije v nadaljevanju. Odločitve se shranjujejo v brskalniku.</p>
{''.join(cards)}
<script>
const KEY='d2_multipage_decisions'; let d=JSON.parse(localStorage.getItem(KEY)||'{{}}');
const cards=[...document.querySelectorAll('.card')];
function render(){{ let n=0; const hide=document.getElementById('hide').checked;
  for(const c of cards){{ const v=d[c.dataset.id]; c.classList.toggle('ok',v==='ok'); c.classList.toggle('wrong',v==='wrong');
    if(v) n++; c.style.display=(hide&&v)?'none':''; }}
  document.getElementById('count').textContent=n+' / '+cards.length+' odločenih'; localStorage.setItem(KEY,JSON.stringify(d)); }}
for(const c of cards) c.querySelectorAll('button').forEach(b=>b.onclick=()=>{{d[c.dataset.id]=b.dataset.v; render();}});
document.getElementById('hide').onchange=render;
document.getElementById('export').onclick=()=>{{const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(d,null,1)],{{type:'application/json'}})); a.download='page_links_decisions.json'; a.click();}};
document.getElementById('imp').onchange=ev=>{{ev.target.files[0].text().then(t=>{{d=Object.assign(d,JSON.parse(t)); render();}});}};
render();
</script></body></html>
"""
    args.review_html.write_text(doc, encoding="utf-8")
    strict = sum(l["status"] == "strict" for l in links.back.values())
    print(f"Links: {len(links.back)} (strict {strict}, weak {len(links.back) - strict})")
    print(f"Review page: {args.review_html.resolve()}")


if __name__ == "__main__":
    main()


# --- Shared prompt sentences (several wordings each, picked at random) ----------

PAGES_INTRO = {
    2: ["Podani sta 2 zaporedni strani.",
        "Na slikah sta 2 zaporedni strani.",
        "Dobiš 2 strani, ki si sledita.",
        "Priloženi sta 2 strani, ena za drugo.",
        "To sta 2 zaporedni strani iz revije."],
    3: ["Podane so {n} zaporedne strani.",          # 3 and 4 pages
        "Na slikah so {n} zaporedne strani.",
        "Dobiš {n} strani, ki si sledijo.",
        "Priložene so {n} strani, ena za drugo.",
        "To so {n} zaporedne strani iz revije."],
    5: ["Podanih je {n} zaporednih strani.",        # 5 or more pages
        "Na slikah je {n} zaporednih strani.",
        "Dobiš {n} strani, ki si sledijo.",
        "Priloženih je {n} strani, ena za drugo.",
        "To je {n} zaporednih strani iz revije."],
}

REBUS_NOTES = [
    "Sličice, ki nadomeščajo besede, preberi kot besede.",
    "Kjer je namesto besede sličica, zapiši besedo.",
    "Sličice v besedilu beri kot besede.",
    "Besede, ki so narisane, zapiši kot navadne besede.",
    "Narisane besede preberi in jih zapiši z besedami.",
]


def pages_intro(n_pages, rng=None):
    """Sentence saying how many consecutive pages are given (correct Slovenian
    grammar for 2, 3-4 and 5+). With rng: a random wording; without: the first."""
    options = PAGES_INTRO[2 if n_pages == 2 else 3 if n_pages in (3, 4) else 5]
    text = rng.choice(options) if rng is not None else options[0]
    return text.format(n=n_pages)


def rebus_note(rng=None):
    return rng.choice(REBUS_NOTES) if rng is not None else REBUS_NOTES[0]
