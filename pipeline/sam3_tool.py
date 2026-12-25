"""SAM 3 backend for page-level, ID-stable visual detections.

Requires the official facebookresearch/sam3 package and a checkpoint you can access.
Coordinates crossing the Gemini/tool boundary: original-page pixel XYXY.

Ported from the previous sam3_boxes_Final.py: score filter, minimum size, NMS and
nested-box suppression. Differences that matter for tool calling:
  * IDs are stable. A detection that Gemini has already seen is never removed or renumbered.
    If a later round finds a larger box around an old one, the old one gets `inside_id`.
  * Page-sized boxes are FLAGGED (`page_like`), not dropped, because full-page art is
    legitimate in a children's magazine. Pass drop_page_like=True for the old behaviour.
  * segment() reports skipped prompts and filter counts back to the controller.
"""
from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = [(230, 0, 30), (0, 110, 255), (0, 160, 60), (240, 130, 0), (150, 30, 230), (0, 170, 170)]
FONT_CANDIDATES = ['DejaVuSans-Bold.ttf', 'Arial Bold.ttf', 'arialbd.ttf', 'LiberationSans-Bold.ttf']


def area_xyxy(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter_area(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    inter = inter_area(a, b)
    union = area_xyxy(a) + area_xyxy(b) - inter
    return inter / union if union else 0.0


def load_font(size):
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def to_numpy(x, torch):
    if torch.is_tensor(x):
        return x.detach().cpu().float().numpy()
    return np.asarray(x)


class Sam3Tool:
    def __init__(self, max_side=1024, confidence=None, nms_iou=0.50, containment=0.80,
                 min_w_frac=0.05, min_h_frac=0.05, page_like_frac=0.95, drop_page_like=False,
                 use_fp16=True):
        import torch
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = build_sam3_image_model().to(self.device).eval()
        # confidence=None keeps the processor's own default threshold (what the previous pipeline effectively used).
        proc_kwargs = {'device': self.device}
        if confidence is not None:
            proc_kwargs['confidence_threshold'] = confidence
        self.processor = Sam3Processor(self.model, **proc_kwargs)
        self.max_side = max_side
        self.confidence = confidence
        self.nms_iou = nms_iou
        self.containment = containment
        self.min_w_frac = min_w_frac
        self.min_h_frac = min_h_frac
        self.page_like_frac = page_like_frac
        self.drop_page_like = drop_page_like
        self.use_fp16 = use_fp16
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.page = None
        self.page_id = None
        self.state = None
        self.scale = 1.0
        self.inference_size = None
        self.detections = {}
        self.next_id = 1
        self.round = 0
        self.used_prompts = set()
        self.history = []
        torch = getattr(self, 'torch', None)
        if torch is not None and self.device == 'cuda':
            torch.cuda.empty_cache()

    def _amp(self):
        if self.device == 'cuda' and self.use_fp16:
            return self.torch.autocast('cuda', dtype=self.torch.float16)
        return contextlib.nullcontext()

    def set_page(self, page: Image.Image, page_id: str):
        self.reset()
        self.page = page.convert('RGB')
        self.page_id = page_id
        w, h = self.page.size
        self.scale = min(1.0, self.max_side / max(w, h))
        if self.scale < 1:
            resized = self.page.resize((round(w * self.scale), round(h * self.scale)), Image.Resampling.BILINEAR)
        else:
            resized = self.page
        self.inference_size = resized.size
        with self.torch.inference_mode(), self._amp():
            self.state = self.processor.set_image(resized)

    # ------------------------------------------------------------- inference
    def _run_prompt(self, prompt, w, h, stats):
        """Run one text prompt; return filtered candidate dicts in original-page pixels."""
        with self.torch.inference_mode(), self._amp():
            if hasattr(self.processor, 'reset_all_prompts'):
                try:  # make sure the previous text prompt does not leak into this one
                    self.processor.reset_all_prompts(self.state)
                except TypeError:
                    pass
            result = self.processor.set_text_prompt(state=self.state, prompt=prompt)
        boxes, scores, masks = result.get('boxes'), result.get('scores'), result.get('masks')
        if boxes is None:
            return []
        boxes = to_numpy(boxes, self.torch)
        if boxes.size == 0:
            return []
        scores = to_numpy(scores, self.torch) if scores is not None else np.ones(len(boxes))
        if masks is not None:
            masks = to_numpy(masks, self.torch)
            if masks.ndim == 4 and masks.shape[1] == 1:
                masks = masks[:, 0]
        candidates = []
        for index, (b, score) in enumerate(zip(boxes, scores)):
            if self.confidence is not None and float(score) < self.confidence:
                stats['low_score'] += 1
                continue
            sw, sh = self.inference_size
            x0, x1 = float(b[0]) * w / sw, float(b[2]) * w / sw
            y0, y1 = float(b[1]) * h / sh, float(b[3]) * h / sh
            box = [max(0, min(w, round(x0))), max(0, min(h, round(y0))),
                   max(0, min(w, round(x1))), max(0, min(h, round(y1)))]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            bw, bh = box[2] - box[0], box[3] - box[1]
            if bw < self.min_w_frac * w or bh < self.min_h_frac * h:
                stats['too_small'] += 1
                continue
            page_like = (bw > self.page_like_frac * w and bh > self.page_like_frac * h) or bw * bh > 0.85 * w * h
            if page_like and self.drop_page_like:
                stats['page_like_dropped'] += 1
                continue
            mask = None
            if masks is not None and index < len(masks):
                m = np.asarray(masks[index]).squeeze()
                if m.ndim == 2:
                    mask = m > 0
            candidates.append(dict(prompt=prompt, prompts=[prompt], box=box, score=float(score),
                                   area=bw * bh, page_like=bool(page_like), _mask_small=mask))
        return candidates

    def _merge(self, candidates, stats, w, h):
        """Greedy NMS against everything already shown, then nested-box suppression.
        Existing detections are never removed or renumbered."""
        # --- stage A: NMS by score (duplicates add their prompt to the survivor)
        survivors = []
        for c in sorted(candidates, key=lambda c: -c['score']):
            dup = next((d for d in list(self.detections.values()) + survivors
                        if iou(c['box'], d['box']) >= self.nms_iou), None)
            if dup is not None:
                for p in c['prompts']:
                    if p not in dup['prompts']:
                        dup['prompts'].append(p)
                stats['duplicate'] += 1
                continue
            survivors.append(c)
        # --- stage B: drop candidates mostly inside a bigger box; larger boxes get IDs first
        added, kept = [], []
        for c in sorted(survivors, key=lambda c: -c['area']):
            container = next((d for d in list(self.detections.values()) + kept
                              if d['area'] > c['area']
                              and inter_area(c['box'], d['box']) / c['area'] >= self.containment), None)
            if container is not None:
                stats['nested'] += 1
                continue
            kept.append(c)
            did = f'd{self.next_id:04d}'
            self.next_id += 1
            det = dict(id=did, prompt=c['prompt'], prompts=c['prompts'], box=c['box'],
                       score=round(c['score'], 4), area=c['area'], round=self.round,
                       page_like=c['page_like'])
            c['id'] = did
            mask = c.pop('_mask_small')
            if mask is not None:
                mask_image = Image.fromarray(mask.astype('uint8') * 255).resize((w, h), Image.Resampling.NEAREST)
                det['mask_area'] = int(np.count_nonzero(np.asarray(mask_image)))
                det['_mask'] = mask_image
            # older detections that sit inside this new, larger box: link them, keep their IDs
            for old in self.detections.values():
                if old['area'] < det['area'] and 'inside_id' not in old \
                        and inter_area(old['box'], det['box']) / old['area'] >= self.containment:
                    old['inside_id'] = did
            self.detections[did] = det
            added.append(did)
        return added

    def segment(self, prompts: list[str]):
        """Run unseen natural-language concept prompts; return authoritative detections."""
        if self.page is None:
            raise RuntimeError('Call set_page before segment')
        w, h = self.page.size
        clean = list(dict.fromkeys(p.strip().lower() for p in prompts if isinstance(p, str) and p.strip()))[:10]
        skipped = [p for p in clean if p in self.used_prompts]
        to_run = [p for p in clean if p not in self.used_prompts]
        self.used_prompts.update(to_run)
        self.round += 1
        stats = dict(low_score=0, too_small=0, page_like_dropped=0, duplicate=0, nested=0)
        candidates = []
        for prompt in to_run:
            candidates.extend(self._run_prompt(prompt, w, h, stats))
        added = self._merge(candidates, stats, w, h)
        self.history.append(dict(prompts=to_run, skipped=skipped, added_ids=added, filtered=stats))
        by_id = {d['id']: d for d in self.public_detections()}
        out = dict(page_id=self.page_id, image_width=w, image_height=h,
                   coordinate_format='xyxy_original_pixels', new_ids=added,
                   new_detections=[by_id[i] for i in added], total_detections=len(self.detections),
                   skipped_prompts=skipped, filtered=stats)
        if skipped:
            out['note'] = 'Skipped prompts were already run earlier on this page; request different concepts.'
        elif not added:
            out['note'] = 'No new regions found. Detections that overlap or sit inside existing boxes were suppressed.'
        return out

    # ---------------------------------------------------------------- output
    def public_detections(self):
        return [{k: v for k, v in d.items() if not k.startswith('_')} for d in self.detections.values()]

    def save_overlay(self, path, max_side=1800, only_ids=None):
        """Numbered overlay, drawn AFTER downscaling so labels stay readable. Colour = tool round.
        only_ids: draw just these detections (used for the final-selection overlay)."""
        image = self.page.copy()
        scale = min(1.0, max_side / max(image.size))
        if scale < 1:
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(image)
        longest = max(image.size)
        line_w = max(2, longest // 450)
        font = load_font(max(16, longest // 70))
        label_rects = []
        for det in self.detections.values():
            if only_ids is not None and det['id'] not in only_ids:
                continue
            color = COLORS[(det['round'] - 1) % len(COLORS)]
            x0, y0, x1, y1 = (v * scale for v in det['box'])
            draw.rectangle((x0, y0, x1, y1), outline=color, width=line_w)
            left, top, right, bottom = draw.textbbox((0, 0), det['id'], font=font)
            tw, th = right - left, bottom - top
            ly = y0 - th - 6 if y0 - th - 6 >= 0 else y0
            lx = x0
            rect = (lx, ly, lx + tw + 8, ly + th + 6)
            while any(not (rect[2] <= r[0] or rect[0] >= r[2] or rect[3] <= r[1] or rect[1] >= r[3]) for r in label_rects):
                lx += tw + 10  # labels from boxes sharing a corner sit side by side
                rect = (lx, ly, lx + tw + 8, ly + th + 6)
            label_rects.append(rect)
            draw.rectangle(rect, fill=color)
            draw.text((lx + 4, ly + 2 - top), det['id'], fill=(255, 255, 255), font=font)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, 'PNG')
        return path

    def save_region_overlay(self, path, regions, max_side=1800):
        """Overlay of final regions only: regions = [(label, xyxy_box), ...] in original-page pixels."""
        image = self.page.copy()
        scale = min(1.0, max_side / max(image.size))
        if scale < 1:
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(image)
        longest = max(image.size)
        line_w = max(3, longest // 350)
        font = load_font(max(18, longest // 60))
        color = (0, 150, 70)
        for label, box in regions:
            x0, y0, x1, y1 = (v * scale for v in box)
            draw.rectangle((x0, y0, x1, y1), outline=color, width=line_w)
            left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
            tw, th = right - left, bottom - top
            ly = y0 - th - 6 if y0 - th - 6 >= 0 else y0
            draw.rectangle((x0, ly, x0 + tw + 8, ly + th + 6), fill=color)
            draw.text((x0 + 4, ly + 2 - top), label, fill=(255, 255, 255), font=font)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, 'PNG')
        return path

    def save_masks(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for det in self.detections.values():
            if '_mask' in det:
                det['_mask'].save(directory / f"{det['id']}.png")