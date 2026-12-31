#!/usr/bin/env python3
"""Template-based ROB RUN item matching for a known 6-by-9 inventory grid.

Uses a coarse-to-fine multi-scale masked grayscale and RGB correlation pipeline.
It does not capture the screen, access the game process, or use a trained model.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rob_run.types import (
    ClassificationError,
    FeatureBankCache,
    ImageRect,
    InventoryBox,
    ItemMatch,
    PreparedItem,
    PreparedTemplate,
    Template,
    TemplateCandidate,
    TemplateGroups,
    TemplateVariant,
)

cv2.setNumThreads(1)

COLUMNS = 6
ROWS = 9
SIZE_PATTERN = re.compile(r"^\s*(\d+)\s*[x×]\s*(\d+)\s*$", re.IGNORECASE)
CELL_PIXELS = 62.2
TEMPLATE_SCALES = (0.390, 0.398, 0.402, 0.404, 0.406, 0.410, 0.414)
MASK_ALPHA_THRESHOLD = 220
COARSE_MIN_SCORE = 0.58
MAX_WORKERS = 16


def _inference_worker_count(task_count: int) -> int:
    """Choose a bounded worker count; ROB_RUN_WORKERS can limit local CPU use."""
    if task_count < 2:
        return 1

    cpu_count_fn = getattr(os, "process_cpu_count", os.cpu_count)
    available_cpus = cpu_count_fn() or os.cpu_count() or 1
    configured = os.environ.get("ROB_RUN_WORKERS")
    try:
        requested = int(configured) if configured is not None else available_cpus
    except ValueError:
        requested = available_cpus

    return max(1, min(task_count, available_cpus, requested, MAX_WORKERS))


# A single shared pool prevents concurrent uploads and the screenshot watcher
# from each creating their own full-size worker pool.
_INFERENCE_WORKER_LIMIT = _inference_worker_count(MAX_WORKERS)
_INFERENCE_EXECUTOR = (
    ThreadPoolExecutor(max_workers=_INFERENCE_WORKER_LIMIT, thread_name_prefix="match")
    if _INFERENCE_WORKER_LIMIT > 1
    else None
)

_FEATURE_BANK_CACHE: FeatureBankCache | None = None
_FEATURE_BANK_CACHE_LOCK = threading.Lock()


def parse_item_size(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, str):
        return None
    match = SIZE_PATTERN.fullmatch(value)
    if not match:
        return None
    width, height = (int(match.group(1)), int(match.group(2)))
    if not (1 <= width <= COLUMNS and 1 <= height <= ROWS):
        return None
    return width, height


def load_templates(
    catalog_path: Path,
    image_dir: Path,
    *,
    allowed_slugs: set[str] | None = None,
    override_dir: Path | None = None,
) -> TemplateGroups:
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ClassificationError(f"Could not read the item catalog ({error.__class__.__name__}).") from None
    if not isinstance(catalog, dict) or not isinstance(catalog.get("items"), list):
        raise ClassificationError("Catalog is missing its items list.")

    grouped: TemplateGroups = {}
    seen: set[tuple[str, str]] = set()
    for item in catalog["items"]:
        if not isinstance(item, dict):
            continue
        size = parse_item_size(item.get("size"))
        slug, name, icon = item.get("slug"), item.get("name"), item.get("icon")
        if (
            size is None
            or not isinstance(slug, str)
            or not slug
            or (allowed_slugs is not None and slug not in allowed_slugs)
            or not isinstance(name, str)
            or not name
            or not isinstance(icon, str)
            or not icon
        ):
            continue
        identity = (slug, icon)
        if identity in seen:
            continue
        seen.add(identity)

        image_path = image_dir / f"{icon}.webp"
        if override_dir is not None:
            for ext in (".png", ".webp"):
                candidate = override_dir / f"{icon}{ext}"
                if candidate.is_file():
                    image_path = candidate
                    break
        source = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if source is None or source.ndim != 3 or source.shape[2] not in (3, 4):
            continue
        if source.shape[2] == 4:
            alpha = source[:, :, 3]
            visible = alpha > MASK_ALPHA_THRESHOLD
            if not np.any(visible):
                continue
            color = source[:, :, :3].copy()
            mask = visible.astype(np.uint8) * 255
        else:
            color = source[:, :, :3].copy()
            mask = np.full(color.shape[:2], 255, dtype=np.uint8)
        if color.size == 0 or np.count_nonzero(mask) < 30:
            continue
        grouped.setdefault(size, []).append(
            Template(
                slug=slug,
                name=name,
                icon=icon,
                width_cells=size[0],
                height_cells=size[1],
                color=color,
                mask=mask,
            )
        )

    if not grouped:
        raise ClassificationError("No usable item templates were found. Run sync_images.py first.")
    _get_feature_banks(grouped)
    return grouped


def _masked_template(template_gray: np.ndarray, mask: np.ndarray) -> PreparedTemplate:
    """Precompute masked TM_CCOEFF_NORMED statistics for fast correlation."""
    weight = (mask > 0).astype(np.float32)
    values = template_gray.astype(np.float32)
    count = float(weight.sum())
    mean = float((values * weight).sum()) / count
    centred = weight * (values - mean)
    energy = max(float((centred * centred).sum()), 1e-6)
    return PreparedTemplate(centred=centred, weight=weight, count=count, energy=energy)


def _masked_ccoeff_normed(
    image: np.ndarray,
    image_sq: np.ndarray,
    prepared: PreparedTemplate,
) -> np.ndarray:
    """Compute masked TM_CCOEFF_NORMED using three plain TM_CCORR passes."""
    numerator = cv2.matchTemplate(image, prepared.centred, cv2.TM_CCORR)
    first = cv2.matchTemplate(image, prepared.weight, cv2.TM_CCORR)
    second = cv2.matchTemplate(image_sq, prepared.weight, cv2.TM_CCORR)
    variance = second - first * first / prepared.count
    flat = variance < 0.5
    variance[flat] = 1.0
    scores = numerator / np.sqrt(variance * prepared.energy)
    scores[flat] = -1.0
    scores[~np.isfinite(scores)] = -1.0
    return scores


def _color_correlation(patch_bgr: np.ndarray, template_bgr: np.ndarray, mask: np.ndarray) -> float:
    """Mean-centered BGR correlation inside opaque icon pixels."""
    opaque = mask > 0
    a = patch_bgr[opaque].astype(np.float32)
    b = template_bgr[opaque].astype(np.float32)
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.sum(a * b) / denominator) if denominator > 1e-5 else 0.0


def _template_scales(template: Template) -> tuple[float, ...]:
    """Use uniform catalog scales for ROB RUN icons, or fit-based scales for tiny synthetic ones."""
    src_h, src_w = template.color.shape[:2]
    tile_w = template.width_cells * CELL_PIXELS
    tile_h = template.height_cells * CELL_PIXELS
    if src_w >= tile_w * 0.6 or src_h >= tile_h * 0.6:
        return TEMPLATE_SCALES
    fit = min(tile_w / max(src_w, 1), tile_h / max(src_h, 1))
    return tuple(fit * fill for fill in (0.72, 0.78, 0.84, 0.90, 0.94))


def _prepare_feature_banks(
    templates: TemplateGroups,
) -> list[PreparedItem]:
    """Build multi-scale fine variants and half-resolution coarse templates once."""
    prepared_items: list[PreparedItem] = []
    for size_templates in templates.values():
        for template in size_templates:
            scales = _template_scales(template)
            variants: list[TemplateVariant] = []
            for scale in scales:
                interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
                color = cv2.resize(template.color, None, fx=scale, fy=scale, interpolation=interp)
                mask = cv2.resize(template.mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                mask = (mask > 0).astype(np.uint8) * 255
                if np.count_nonzero(mask) < 30:
                    continue
                gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
                variants.append(
                    TemplateVariant(
                        gray=gray,
                        mask=mask,
                        color=color,
                        prepared=_masked_template(gray, mask),
                    )
                )
            if not variants:
                continue

            mid_index = min(4, len(variants) - 1)
            mid_variant = variants[mid_index]
            sparse = (
                np.count_nonzero(mid_variant.mask) / mid_variant.mask.size < 0.55
                or min(mid_variant.gray.shape) < 20
            )
            if sparse and len(variants) >= 3:
                coarse_indices = (0, mid_index, len(variants) - 1)
            else:
                coarse_indices = (mid_index,)

            coarse_list: list[CoarseTemplate] = []
            for idx in dict.fromkeys(coarse_indices):
                variant = variants[idx]
                c_gray = cv2.resize(variant.gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                c_mask = cv2.resize(variant.mask, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
                c_mask = (c_mask > 0).astype(np.uint8) * 255
                if c_gray.shape[0] < 3 or c_gray.shape[1] < 3 or np.count_nonzero(c_mask) < 8:
                    continue
                coarse_list.append((c_gray.shape, _masked_template(c_gray, c_mask)))

            if not coarse_list:
                continue

            prepared_items.append(
                PreparedItem(
                    template=template,
                    variants=tuple(variants),
                    coarse=tuple(coarse_list),
                    max_width=max(v.gray.shape[1] for v in variants),
                    max_height=max(v.gray.shape[0] for v in variants),
                )
            )
    return prepared_items


def _get_feature_banks(
    templates: TemplateGroups,
) -> list[PreparedItem]:
    """Reuse prepared template banks for repeated screenshots with the same catalog."""
    global _FEATURE_BANK_CACHE
    with _FEATURE_BANK_CACHE_LOCK:
        cached = _FEATURE_BANK_CACHE
        if cached is not None and cached[0] is templates:
            return cached[1]
        bank = _prepare_feature_banks(templates)
        _FEATURE_BANK_CACHE = (templates, bank)
        return bank


def _rect_overlap(a: ImageRect, b: ImageRect) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return intersection / max(1, area)


def _overlaps(a: ItemMatch, b: ItemMatch) -> bool:
    return not (
        a.column + a.width_cells <= b.column
        or b.column + b.width_cells <= a.column
        or a.row + a.height_cells <= b.row
        or b.row + b.height_cells <= a.row
    )


def _is_ambiguous_candidate(
    score: float,
    template: Template,
    rect: ImageRect,
    candidates: list[TemplateCandidate],
    ambiguity_margin: float,
) -> bool:
    """Flag a match only when a different item has a similarly strong overlapping score."""
    return any(
        other.slug != template.slug
        and abs(score - value) < ambiguity_margin
        and _rect_overlap(rect, other_rect) > 0.5
        for value, other, other_rect in candidates
    )


def _match_item_candidates(
    item: PreparedItem,
    coarse_img: np.ndarray,
    coarse_sq: np.ndarray,
    gray_f: np.ndarray,
    gray_sq: np.ndarray,
    region_bgr: np.ndarray,
    min_gray_confidence: float,
    min_color_confidence: float,
) -> list[TemplateCandidate]:
    scores = np.full(coarse_img.shape, -1.0, dtype=np.float32)
    for shape, prepared in item.coarse:
        if shape[0] >= coarse_img.shape[0] or shape[1] >= coarse_img.shape[1]:
            continue
        match = _masked_ccoeff_normed(coarse_img, coarse_sq, prepared)
        target = scores[: match.shape[0], : match.shape[1]]
        np.maximum(target, match, out=target)

    coarse_threshold = min(COARSE_MIN_SCORE, min_gray_confidence * 0.75)
    maxima = cv2.dilate(scores, np.ones((7, 7), np.uint8))
    yy, xx = np.where((scores >= coarse_threshold) & (scores >= maxima - 1e-6))
    if yy.size == 0:
        return []

    order = np.argsort(scores[yy, xx])[::-1][:80]
    candidates: list[TemplateCandidate] = []
    region_h, region_w = gray_f.shape

    for index in order:
        x = int(xx[index]) * 2
        y = int(yy[index]) * 2
        sx = max(0, x - 5)
        sy = max(0, y - 5)
        ex = min(region_w, x + item.max_width + 6)
        ey = min(region_h, y + item.max_height + 6)
        roi_g = gray_f[sy:ey, sx:ex]
        roi_sq = gray_sq[sy:ey, sx:ex]

        for variant in item.variants:
            th, tw = variant.gray.shape
            if th > roi_g.shape[0] or tw > roi_g.shape[1]:
                continue
            precise = _masked_ccoeff_normed(roi_g, roi_sq, variant.prepared)
            _, gray_score, _, (dx, dy) = cv2.minMaxLoc(precise)
            if gray_score < min_gray_confidence:
                continue
            px, py = sx + dx, sy + dy
            color_score = _color_correlation(
                region_bgr[py : py + th, px : px + tw],
                variant.color,
                variant.mask,
            )
            if color_score < min_color_confidence:
                continue
            candidates.append((min(float(gray_score), color_score), item.template, (px, py, px + tw, py + th)))
    return candidates


def classify_inventory(
    image_bgr: np.ndarray,
    box: InventoryBox,
    templates: TemplateGroups,
    *,
    min_confidence: float = 0.82,
    ambiguity_margin: float = 0.025,
) -> list[ItemMatch]:
    """Classify a known 6×9 grid with coarse-to-fine masked gray + RGB correlation."""
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] < 3:
        raise ClassificationError("Expected a decoded color screenshot.")

    x, y, width, height = box
    image_h, image_w = image_bgr.shape[:2]

    if (
        width <= 0
        or height <= 0
        or x < 0
        or y < 0
        or x + width > image_w
        or y + height > image_h
    ):
        raise ClassificationError("Inventory box must be a positive rectangle inside the screenshot.")

    cell_w = width / COLUMNS
    cell_h = height / ROWS

    if abs(cell_w - cell_h) / max(cell_w, cell_h) > 0.18:
        raise ClassificationError(
            "Inventory box should cover the full 6-by-9 grid with near-square cells."
        )

    inventory = image_bgr[y : y + height, x : x + width]
    canonical_w = round(COLUMNS * CELL_PIXELS)
    canonical_h = round(ROWS * CELL_PIXELS)
    interpolation = cv2.INTER_AREA if width > canonical_w or height > canonical_h else cv2.INTER_LINEAR
    region_bgr = cv2.resize(inventory, (canonical_w, canonical_h), interpolation=interpolation)
    gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)

    gray_f = gray.astype(np.float32)
    gray_f -= float(gray_f.mean())
    gray_sq = gray_f * gray_f

    coarse_img = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
    coarse_img -= float(coarse_img.mean())
    coarse_sq = coarse_img * coarse_img

    # Apply conservative grayscale and color thresholds at the default
    # confidence, while allowing callers to explicitly request lower thresholds.
    min_gray = max(min_confidence, 0.86) if min_confidence >= 0.82 else min_confidence
    min_color = min_confidence

    prepared_items = _get_feature_banks(templates)
    candidates: list[TemplateCandidate] = []

    if _INFERENCE_EXECUTOR is not None and len(prepared_items) >= 4:
        for found in _INFERENCE_EXECUTOR.map(
            lambda item: _match_item_candidates(
                item,
                coarse_img,
                coarse_sq,
                gray_f,
                gray_sq,
                region_bgr,
                min_gray,
                min_color,
            ),
            prepared_items,
        ):
            candidates.extend(found)
    else:
        for item in prepared_items:
            candidates.extend(
                _match_item_candidates(
                    item,
                    coarse_img,
                    coarse_sq,
                    gray_f,
                    gray_sq,
                    region_bgr,
                    min_gray,
                    min_color,
                )
            )

    candidates.sort(key=lambda entry: entry[0], reverse=True)

    accepted: list[ItemMatch] = []
    used_rects: list[ImageRect] = []
    for score, template, rect in candidates:
        if any(_rect_overlap(rect, seen) > 0.35 for seen in used_rects):
            continue
        cx = (rect[0] + rect[2]) * 0.5 / CELL_PIXELS
        cy = (rect[1] + rect[3]) * 0.5 / CELL_PIXELS
        column = max(0, min(COLUMNS - template.width_cells, round(cx - template.width_cells * 0.5)))
        row = max(0, min(ROWS - template.height_cells, round(cy - template.height_cells * 0.5)))
        candidate_match = ItemMatch(
            slug=template.slug,
            name=template.name,
            icon=template.icon,
            column=column,
            row=row,
            width_cells=template.width_cells,
            height_cells=template.height_cells,
            confidence=round(score, 4),
            ambiguous=False,
        )
        if any(_overlaps(candidate_match, chosen) for chosen in accepted):
            continue
        ambiguous = _is_ambiguous_candidate(score, template, rect, candidates, ambiguity_margin)
        used_rects.append(rect)
        accepted.append(
            ItemMatch(
                slug=template.slug,
                name=template.name,
                icon=template.icon,
                column=column,
                row=row,
                width_cells=template.width_cells,
                height_cells=template.height_cells,
                confidence=round(score, 4),
                ambiguous=ambiguous,
            )
        )

    return sorted(accepted, key=lambda match: (match.row, match.column))


def parse_box(value: str) -> ImageRect:
    """Parse an inventory rectangle passed as X,Y,WIDTH,HEIGHT."""
    try:
        parts = tuple(int(part.strip()) for part in value.split(","))
    except ValueError:
        parts = ()

    if len(parts) != 4:
        raise argparse.ArgumentTypeError("box must be X,Y,WIDTH,HEIGHT")
    if parts[2] <= 0 or parts[3] <= 0:
        raise argparse.ArgumentTypeError("box WIDTH and HEIGHT must be positive")
    return parts  # type: ignore[return-value]


def main() -> int:
    parser = argparse.ArgumentParser(description="Match cached ROB RUN item icons in a known inventory grid.")
    parser.add_argument("screenshot", type=Path, help="Screenshot file to analyze (read-only).")
    parser.add_argument("--box", required=True, type=parse_box, help="6x9 grid rectangle as X,Y,WIDTH,HEIGHT.")
    parser.add_argument("--cache-dir", type=Path, default=Path(__file__).resolve().parent / "cache" / "metaforge-rob-run")
    parser.add_argument("--min-confidence", type=float, default=0.82)
    args = parser.parse_args()

    image = cv2.imread(str(args.screenshot), cv2.IMREAD_COLOR)
    if image is None:
        print("Error: screenshot could not be decoded.", file=sys.stderr)
        return 2
    root = args.cache_dir.expanduser()
    try:
        templates = load_templates(root / "catalog.json", root / "items")
        results = classify_inventory(image, args.box, templates, min_confidence=args.min_confidence)
    except (ClassificationError, cv2.error, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    print(json.dumps([asdict(match) for match in results], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
