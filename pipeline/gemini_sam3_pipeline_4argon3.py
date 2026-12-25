"""Ciciban hybrid: original Gemini-to-SAM3 detection + improved work-level text and JSONL.

Keep the original sam3_tool.py next to this file. Nothing in the SAM module
needs changing. The PDF pages are NOT split. Bounding boxes remain in original
rendered-image pixel coordinates, xyxy. No generated image descriptions are
saved as captions; captions must be transcribed from visible page text.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw
from google import genai
from google.genai import types
from sam3_tool import Sam3Tool

# MODEL = "gemini-3.1-pro-preview"
MODEL="gemini-4-argon"
#4 argon probaj
TOOL_NAME = "segment_with_sam3"
TOOL = types.Tool(function_declarations=[types.FunctionDeclaration(
    name=TOOL_NAME,
    description=(
        "Detect visual regions on this exact scanned page using SAM 3. "
        "Supply 1-10 concise English noun phrases for content actually visible. "
        "Include standalone illustrations AND small pictograms replacing words in rebuses. "
        "Detections return stable IDs and original-page pixel xyxy boxes. "
        "Do not repeat earlier prompts."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={"prompts": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(type=types.Type.STRING),
        )},
        required=["prompts"],
    ),
)])

CONTROLLER = """You guide SAM 3 segmentation for a historical Slovene children's magazine.
A scan may show two facing pages. Do not split them.
Find (a) distinct whole illustrations belonging to stories, plays, poems, or songs,
and (b) small rebus pictures replacing words inside text.
Call segment_with_sam3 using page-specific short English object/concept prompts.
Use broad terms (drawing, illustration) plus concrete visible concepts, including
small rebus symbols. SAM 3 often returns individual figures; Python can union IDs
belonging to a single illustration later. Do not seek large page-wide boxes if
only parts of the page contain artwork. After the overlay, check for missed art.
You may make at most {max_rounds} segmentation rounds. Stop early if complete.
Do NOT extract or describe the page text in this stage.
"""

FINAL = """Read this historical Slovenian magazine page/spread. Preserve the ORIGINAL printed
Slovenian words and the correct reading order (on two-page spreads read the left
printed page before the right; within each printed page follow actual columns).
Do not use narrative plausibility to reorder dialogue. Never invent OCR text.

CRITICAL DEFINITION OF CONTENT BLOCK:
ONE content block = ONE independent literary work or activity, NOT one column,
not the left or right side of a spread, not one OCR region and not one scene.
A story, play, poem or song spanning multiple printed pages/columns MUST be
ONE block with its ENTIRE text in true reading order and ALL accompanying
illustration region_keys. Do not split it when the text crosses the middle
of the scanned spread, when a new speaker talks, or when an illustration
interrupts the text. A new block is justified ONLY by a genuinely new,
independent title/work/activity. Never put a title by itself in a separate
content block: title is metadata for that literary work.

EXAMPLES FOR THIS MAGAZINE (not a transcription instruction):
- 'ČUDEŽNE PUNČKE': ONE play block with all dialogue and TWO illustrations.
- 'Potepinski ježek': ONE story block with its full text and FIVE illustrations.
- 'TRIJE PASTIRČKI IN PTIČICA': ONE rebus block containing title and the
  entire ordered mixture of words and word-replacing pictures.
A normal illustrated work of ANY type (story, play, song, poem) follows the
SAME format: whole text plus images associated with the WHOLE work.
Maintain the original characters, diacritics, punctuation and order.
METADATA FOR EACH CONTENT BLOCK:
Extract title, author, and illustrator as SEPARATE fields.
- title: exact printed work title, if present; otherwise null.
- author: exact printed writer name, only when explicitly credited; otherwise null.
- illustrator: exact printed illustrator or drawn name, only when explicitly credited;
  otherwise null.
- Never infer identities from the story, illustrations, or nearby works.
- Do not confuse writer and illustrator.
- Do not repeat the title or these author/illustrator credits in `text` or
  in rebus `segments`. Otherwise preserve EVERY printed character in the
  work's content and its true reading order. If a credit is ambiguous,
  leave the metadata field null rather than deleting uncertain printed text.
- A two-page spread may contain multiple works with different credits.

There are TWO content modes, per logical content block:
A. NORMAL story/play/poem/song/article: transcribe the whole block in `text` once.
   Set `segments` to []. Set `region_keys` to the illustrations that belong to the block.
   They are illustrations of the block as a whole: no sentence-level links needed.
B. REBUS: images REPLACE WORDS in the reading sequence. Set `text` to null.
   In `segments`, alternate literal printed text (type=text, text=...) with
   picture placeholders (type=visual_reference, region_key=..., label=...).
   Read EVERY picture in order. Label is the contextual Slovenian word or phrase,
   NOT a visual description and not a printed caption. If uncertain use null.
   Every pictogram needs its own region_key, even if SAM 3 failed to detect it.
   An unresolved pictogram should be declared in visual_regions with detection_ids=[]
   and later Python will mark its box as null. Do not assign a random nearby box.
   Do not duplicate the rebus as a separate plain-text transcription.

For ALL pages, group SAM 3 detection IDs into complete independent illustrations.
For a rebus keep each inline pictogram separate. Use only detection IDs listed in
DETECTION MANIFEST; Python supplies all boxes. Printed captions are ONLY words
actually printed as captions next to pictures; otherwise printed_caption=null.
An illustration credit and nearby story dialogue are never captions.

Use unique content IDs t01, t02,... and unique visual region_keys v01, v02,...
Every region_key referenced by a content block or rebus segment MUST be present
in visual_regions. For normal illustrations, relation=illustrates_block;
for rebus pictograms, relation=replaces_text. Set passage_id=null.
For rebus set region_keys to the visual region_keys referenced by its segments.
For normal blocks set region_keys to their associated illustrations.
PAGE-LEVEL METADATA TEXT:
Extract all visible printed text that does not belong to any independent
literary work, article, poem, story, play, song, rebus, puzzle, or other
content block. Store ONLY this remaining printed text in page_meta_text.
Examples: printed page numbers, magazine masthead or name, volume and issue
numbers, publication dates, publisher/editor/printer credits, editorial
address, subscription information, and standalone printed slogans that do
not belong to a work.
- Keep original spelling, punctuation, capitalization, and reading order.
- When a scan shows two printed pages, include metadata from each in order.
- Do not invent details or infer them from the PDF filename.
- Do not duplicate text stored in a work title, author, illustrator, text,
  rebus segments, or printed illustration caption.
- Do not move crossword clues, actual story text, or article text into metadata.
- If none is present, set page_meta_text=null; otherwise use one string with
  newline separators (not a list).
Report clearly missing image detections in missing_regions.
Return ONLY schema-compliant JSON.
"""

# Explicit schema with simple required fields keeps Gemini outputs predictable.
# `text` in content_blocks contains the full block, including original Slovenian.
FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        "page_meta_text": {"type": ["string", "null"]},
        "content_blocks": {"type": "array", "items": {
            "type": "object", "properties": {
                "id": {"type": "string"},
                "type": {"type": "string"},
                "title": {"type": ["string", "null"]},
                "author": {"type": ["string", "null"]},
                "illustrator": {"type": ["string", "null"]},
                "text": {"type": ["string", "null"]},
                "region_keys": {"type": "array", "items": {"type": "string"}},
                "segments": {"type": "array", "items": {
                    "type": "object", "properties": {
                        "type": {"type": "string"},
                        "text": {"type": ["string", "null"]},
                        "region_key": {"type": ["string", "null"]},
                        "label": {"type": ["string", "null"]},
                    },
                    "required": ["type", "text", "region_key", "label"],
                }},
            },
            "required": ["id", "type", "title", "author", "illustrator", "text", "region_keys", "segments"],
        }},
        "visual_regions": {"type": "array", "items": {
            "type": "object", "properties": {
                "region_key": {"type": "string"},
                "detection_ids": {"type": "array", "items": {"type": "string"}},
                "type": {"type": "string"},
                "printed_caption": {"type": ["string", "null"]},
                "related_block_ids": {"type": "array", "items": {"type": "string"}},
                "relation": {"type": "string"},
                "passage_id": {"type": ["string", "null"]},
            },
            "required": ["region_key", "detection_ids", "type", "printed_caption",
                         "related_block_ids", "relation", "passage_id"],
        }},
        "missing_regions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["page_meta_text", "content_blocks", "visual_regions", "missing_regions"],
}



def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def img_part(image):
    buff = io.BytesIO()
    image.convert("RGB").save(buff, format="JPEG", quality=90)
    return types.Part.from_bytes(data=buff.getvalue(), mime_type="image/jpeg")


def pdf_page(doc, i, dpi):
    pix = doc[i].get_pixmap(matrix=pymupdf.Matrix(dpi / 72, dpi / 72), alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def ask(client, model, contents, config, tries=3):
    for attempt in range(tries):
        try:
            return client.models.generate_content(model=model, contents=contents, config=config)
        except Exception as exc:
            # A 400 indicates a malformed/incompatible request, not a transient timeout.
            if "400 INVALID_ARGUMENT" in str(exc):
                raise
            if attempt + 1 == tries:
                raise
            delay = min(25, 2 ** attempt * 3)
            log(f"Gemini request failed: {exc}; retrying in {delay}s")
            time.sleep(delay)


def union_boxes(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def final_overlay(image, regions, path):
    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    for reg in regions:
        x1, y1, x2, y2 = reg["box_2d"]
        draw.rectangle([x1, y1, x2, y2], outline="red", width=7)
        draw.text((x1 + 5, max(0, y1 - 18)), reg["id"], fill="red")
    vis.save(path)


def coalesce_continued_works(source_blocks):
    """Conservative recovery from split-spread extraction; preserve genuine works.

    The prompt should already output one work. This only repairs the common case
    where Gemini makes a title-only block or a same-type untitled continuation.
    """
    merged = []
    warnings = []
    for raw in source_blocks:
        block = dict(raw)
        kind = (block.get("type") or "other").lower()
        block["type"] = kind
        # A title-only block (as in the earlier page 7 output) belongs to the
        # immediately following work if that work has no title.
        if merged and not block.get("title") and kind != "rebus":
            previous = merged[-1]
            pkind = (previous.get("type") or "other").lower()
            both_normal = pkind != "rebus" and kind != "rebus"
            same_work_type = pkind == kind or pkind in {"text", "other"} or kind in {"text", "other"}
            if both_normal and same_work_type and previous.get("title"):
                # If both blocks are consecutive and the new one is untitled,
                # merge their text/images rather than breaking a continuing play.
                # This can be ambiguous for genuinely untitled works: flag it.
                a = previous.get("text") or ""
                b = block.get("text") or ""
                previous["text"] = (a.rstrip() + "\n" + b.lstrip()).strip()
                # Preserve credits if Gemini placed them on the continuation.
                for field in ("author", "illustrator"):
                    old, new = previous.get(field), block.get(field)
                    if not old and new:
                        previous[field] = new
                    elif old and new and old != new:
                        warnings.append(f"conflicting_{field}_in_merged_blocks_review")
                previous["region_keys"] = list(dict.fromkeys(
                    (previous.get("region_keys") or []) + (block.get("region_keys") or [])))
                if pkind in {"text", "other"} and kind not in {"text", "other"}:
                    previous["type"] = kind
                warnings.append("auto_merged_untitled_continuation_review")
                continue
        merged.append(block)

    # Attach a standalone heading to the next rebus/work; never leave the
    # heading as an independent document when it directly precedes its body.
    i = 0
    while i + 1 < len(merged):
        first, second = merged[i], merged[i+1]
        if (first.get("type") in {"title", "heading"}
                and not first.get("title")
                and (first.get("text") or "").strip()
                and not second.get("title")):
            second["title"] = first["text"].strip()
            merged.pop(i)
            continue
        i += 1
    return merged, warnings


def validate_and_build(data, manifest, page, page_id):
    """Resolve model detection IDs, then export the simple two-mode schema.

    Normal: text + images. Rebus: ordered segments with inline image boxes and labels.
    SAM 3 alone supplies coordinates. Missing rebus boxes remain null.
    """
    registry = {d["id"]: d for d in manifest}
    problems = list(data.get("missing_regions") or [])
    source_blocks, merge_warnings = coalesce_continued_works(data.get("content_blocks") or [])
    problems.extend(merge_warnings)
    raw_regions = data.get("visual_regions") or []
    region_lookup = {}
    for reg in raw_regions:
        key = reg.get("region_key")
        if not key or key in region_lookup:
            problems.append(f"duplicate_or_empty_region_key:{key}")
            continue
        ids = list(dict.fromkeys(reg.get("detection_ids") or []))
        missing = [i for i in ids if i not in registry]
        if missing:
            problems.append(f"{key}:unknown_detections:{missing}")
        ids = [i for i in ids if i in registry]
        bbox = union_boxes([registry[i]["box"] for i in ids]) if ids else None
        if bbox is not None:
            bbox = [max(0, min(page.width, bbox[0])),
                    max(0, min(page.height, bbox[1])),
                    max(0, min(page.width, bbox[2])),
                    max(0, min(page.height, bbox[3]))]
        region_lookup[key] = {
            "box_2d": bbox,
            "printed_caption": reg.get("printed_caption") or None,
            "detection_ids": ids,
            "type": reg.get("type"),
        }
    blocks = []
    overlay_regions = []
    overlay_number = 0
    for raw in source_blocks:
        kind = (raw.get("type") or "other").lower()
        keys = list(dict.fromkeys(raw.get("region_keys") or []))
        block = {
            "id": raw.get("id"),
            "type": kind,
            "title": raw.get("title"),
            "author": raw.get("author"),
            "illustrator": raw.get("illustrator"),
        }
        if kind == "rebus":
            block["segments"] = []
            for seg in raw.get("segments") or []:
                if seg.get("type") == "text":
                    if seg.get("text"):
                        block["segments"].append({"type": "text", "text": seg["text"]})
                    continue
                if seg.get("type") != "visual_reference":
                    problems.append(f"{block['id']}:unknown_segment_type")
                    continue
                key = seg.get("region_key")
                source = region_lookup.get(key)
                if source is None:
                    problems.append(f"{block['id']}:undefined_pictogram:{key}")
                bbox = source["box_2d"] if source else None
                if bbox is None:
                    problems.append(f"{block['id']}:unlocalized_pictogram:{key}")
                block["segments"].append({
                    "type": "image", "box_2d": bbox, "label": seg.get("label"),
                    "localization_status": "detected" if bbox else "missing",
                })
                if key not in keys:
                    problems.append(f"{block['id']}:pictogram_missing_from_region_keys:{key}")
                if bbox:
                    overlay_number += 1
                    overlay_regions.append({"id": f"v{overlay_number:02d}", "box_2d": bbox})
            if raw.get("text"):
                problems.append(f"{block['id']}:rebus_has_duplicate_text")
            if not block["segments"]:
                problems.append(f"{block['id']}:empty_rebus")
        else:
            block["text"] = raw.get("text")
            block["images"] = []
            if not block["text"]:
                problems.append(f"{block['id']}:missing_text")
            if raw.get("segments"):
                problems.append(f"{block['id']}:normal_block_should_not_have_segments")
            for key in keys:
                source = region_lookup.get(key)
                if source is None:
                    problems.append(f"{block['id']}:undefined_image:{key}")
                    continue
                if source["box_2d"] is None:
                    problems.append(f"{block['id']}:unlocalized_image:{key}")
                    continue
                img = {"box_2d": source["box_2d"], "printed_caption": source["printed_caption"]}
                block["images"].append(img)
                overlay_number += 1
                overlay_regions.append({"id": f"v{overlay_number:02d}", "box_2d": img["box_2d"]})
        blocks.append(block)
    return {
        "page_id": page_id,
        "page_meta_text": data.get("page_meta_text"),
        "content_blocks": blocks,
        "needs_review": bool(problems),
        "review_reasons": list(dict.fromkeys(problems)),
        "image_width": page.width,
        "image_height": page.height,
        "coordinate_format": "xyxy_original_pixels",
    }, overlay_regions


def run_page(client, sam, page, page_id, folder, args):
    folder.mkdir(parents=True, exist_ok=True)
    image_path = folder / f"{page_id}.png"
    page.save(image_path)
    log(f"{page_id}: preparing SAM 3 features")
    sam.set_page(page, page_id)
    orig = img_part(page)
    conversation = [types.Content(role="user", parts=[
        types.Part.from_text(text=CONTROLLER.format(max_rounds=args.max_rounds)), orig
    ])]
    calls_log = []
    overlay_path = folder / f"{page_id}_overlay.png"

    for round_n in range(args.max_rounds):
        opts = {"tools": [TOOL]}
        if round_n == 0 and not args.no_force_first_call:
            opts["tool_config"] = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode="ANY", allowed_function_names=[TOOL_NAME]))
        log(f"{page_id}: Gemini tool round {round_n + 1}/{args.max_rounds}")
        response = ask(client, args.model, conversation, types.GenerateContentConfig(**opts))
        if not response.candidates:
            raise RuntimeError("Gemini returned no candidate")
        model_content = response.candidates[0].content
        # Unmodified content preserves Gemini thought signatures.
        conversation.append(model_content)
        function_calls = [p.function_call for p in model_content.parts or [] if p.function_call]
        if not function_calls:
            break
        responses = []
        for call in function_calls:
            if call.name != TOOL_NAME:
                result = {"error": f"Unknown tool: {call.name}"}
            else:
                prompts = dict(call.args or {}).get("prompts", [])
                if isinstance(prompts, str):
                    prompts = [prompts]
                log(f"{page_id}: SAM 3 prompts: {prompts}")
                try:
                    result = sam.segment(prompts)
                except Exception as exc:
                    result = {"error": f"{type(exc).__name__}: {exc}"}
            calls_log.append({"round": round_n + 1, "name": call.name,
                              "args": dict(call.args or {}), "result": result})
            responses.append(types.Part(function_response=types.FunctionResponse(
                name=call.name, response=result)))
        # Tool response first, then an ordinary user message with the visual overlay.
        conversation.append(types.Content(role="user", parts=responses))
        sam.save_overlay(overlay_path)
        conversation.append(types.Content(role="user", parts=[
            types.Part.from_text(text="Numbered SAM 3 overlay. Check for missed illustrations and inline rebus pictograms."),
            img_part(Image.open(overlay_path)),
        ]))

    sam.save_overlay(overlay_path)
    manifest = sam.public_detections()
    (folder / f"{page_id}_detections.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"{page_id}: final structure, OCR and relations")
    final = ask(client, args.model, [types.Content(role="user", parts=[
        types.Part.from_text(text=FINAL + "\nDETECTION MANIFEST:\n" + json.dumps(manifest, ensure_ascii=False)),
        orig, types.Part.from_text(text="Detection overlay:"), img_part(Image.open(overlay_path)),
    ])], types.GenerateContentConfig(
        response_mime_type="application/json", response_json_schema=FINAL_SCHEMA))
    data = json.loads(final.text)
    record, overlay_regions = validate_and_build(data, manifest, page, page_id)
    (folder / f"{page_id}_gemini_raw.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    record["image_path"] = str(image_path)
    (folder / f"{page_id}_annotation.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / f"{page_id}_tool_log.json").write_text(
        json.dumps(calls_log, ensure_ascii=False, indent=2), encoding="utf-8")
    final_overlay(page, overlay_regions, folder / f"{page_id}_final_boxes.png")
    sam.save_masks(folder / f"{page_id}_masks")
    return record


def parse_pages(spec, count):
    indices = []
    for token in spec.split(","):
        if "-" in token:
            first, last = map(int, token.split("-", 1))
            indices.extend(range(first - 1, last))
        else:
            indices.append(int(token) - 1)
    indices = list(dict.fromkeys(indices))
    if any(i < 0 or i >= count for i in indices):
        raise ValueError(f"Page indices must be between 1 and {count}")
    return indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--pages", default="5,7,10")
    ap.add_argument("--out", default="out")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--dpi", type=int, default=160)
    ap.add_argument("--sam-max-side", type=int, default=1024)
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--min-frac", type=float, default=0.01)
    ap.add_argument("--containment", type=float, default=1.1)
    ap.add_argument("--nms-iou", type=float, default=0.5)
    ap.add_argument("--confidence", type=float, default=None)
    ap.add_argument("--no-force-first-call", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        ap.error("Set GEMINI_API_KEY first")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=args.timeout * 1000))
    sam = Sam3Tool(max_side=args.sam_max_side, confidence=args.confidence,
                   nms_iou=args.nms_iou, containment=args.containment,
                   min_w_frac=args.min_frac, min_h_frac=args.min_frac)
    log("SAM 3 ready; opening PDF")
    doc = pymupdf.open(args.pdf)
    records = []
    for index in parse_pages(args.pages, len(doc)):
        page_id = f"{Path(args.pdf).stem}_page_{index + 1:03d}"
        folder = out / page_id
        cached = folder / f"{page_id}_annotation.json"
        try:
            if cached.exists() and not args.force:
                log(f"{page_id}: using cached annotation")
                record = json.loads(cached.read_text(encoding="utf-8"))
            else:
                record = run_page(client, sam, pdf_page(doc, index, args.dpi), page_id, folder, args)
            records.append(record)
        except Exception as exc:
            log(f"{page_id} FAILED: {exc}")
            (out / f"{page_id}_error.txt").write_text(str(exc), encoding="utf-8")
    destination = out / f"{Path(args.pdf).stem}_dataset.jsonl"
    with destination.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    log(f"Saved {len(records)} pages to {destination}")


if __name__ == "__main__":
    main()
