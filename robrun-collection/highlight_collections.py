#!/usr/bin/env python3
"""Write a screenshot copy with confidently recognized collection items boxed in cyan."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

import classifier

CYAN = (255, 255, 0)  # OpenCV BGR


def load_collection_data(path: Path) -> tuple[set[str], dict[str, list[str]]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise classifier.ClassificationError(f"Could not read collection recipes ({error.__class__.__name__}).") from None
    if not isinstance(data, dict) or not isinstance(data.get("recipes"), list):
        raise classifier.ClassificationError("Collection data is missing its recipes list.")

    member_slugs: set[str] = set()
    recipes_for_slug: dict[str, list[str]] = {}
    for recipe in data["recipes"]:
        if not isinstance(recipe, dict) or not isinstance(recipe.get("id"), str):
            continue
        recipe_id = recipe["id"]
        items = recipe.get("items")
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("slug"), str):
                slug = item["slug"]
                member_slugs.add(slug)
                recipes_for_slug.setdefault(slug, []).append(recipe_id)
    if not member_slugs:
        raise classifier.ClassificationError("No collection ingredient slugs were found.")
    return member_slugs, recipes_for_slug


def collection_matches(
    matches: Iterable[classifier.ItemMatch],
    member_slugs: set[str],
    *,
    min_confidence: float,
) -> list[classifier.ItemMatch]:
    """Keep only high-confidence, non-ambiguous detections that are recipe ingredients."""
    return [
        match
        for match in matches
        if match.slug in member_slugs and not match.ambiguous and match.confidence >= min_confidence
    ]


def draw_highlights(
    image: np.ndarray,
    matches: Iterable[classifier.ItemMatch],
    box: tuple[int, int, int, int],
    *,
    thickness: int = 4,
) -> np.ndarray:
    output = image.copy()
    x, y, width, height = box
    cell_width, cell_height = width / classifier.COLUMNS, height / classifier.ROWS
    for match in matches:
        x1 = x + round(match.column * cell_width) + 2
        y1 = y + round(match.row * cell_height) + 2
        x2 = x + round((match.column + match.width_cells) * cell_width) - 2
        y2 = y + round((match.row + match.height_cells) * cell_height) - 2
        cv2.rectangle(output, (x1, y1), (x2, y2), CYAN, thickness, lineType=cv2.LINE_8)
    return output


def parse_box(value: str) -> tuple[int, int, int, int]:
    try:
        values = tuple(int(part.strip()) for part in value.split(","))
    except ValueError:
        values = ()
    if len(values) != 4:
        raise argparse.ArgumentTypeError("box must be X,Y,WIDTH,HEIGHT")
    return values  # type: ignore[return-value]


def main() -> int:
    parser = argparse.ArgumentParser(description="Highlight collection ingredients in cyan on a copy of the screenshot.")
    parser.add_argument("screenshot", type=Path)
    parser.add_argument("--box", type=parse_box, help="Grid rectangle X,Y,WIDTH,HEIGHT; defaults to the full image.")
    parser.add_argument("--output", type=Path, help="Output PNG path; defaults to '<input> - collections cyan.png'.")
    parser.add_argument("--cache-dir", type=Path, default=Path(__file__).resolve().parent / "cache" / "metaforge-rob-run")
    parser.add_argument("--recipes", type=Path, default=Path(__file__).resolve().parent / "data" / "collections.json")
    parser.add_argument("--overrides-dir", type=Path, default=Path(__file__).resolve().parent / "data" / "icon_overrides")
    parser.add_argument("--min-confidence", type=float, default=0.82)
    args = parser.parse_args()

    image = cv2.imread(str(args.screenshot), cv2.IMREAD_COLOR)
    if image is None:
        print("Error: screenshot could not be decoded.", file=sys.stderr)
        return 2
    height, width = image.shape[:2]
    box = args.box or (0, 0, width, height)
    output_path = args.output or args.screenshot.with_name(f"{args.screenshot.stem} - collections cyan.png")

    try:
        members, _ = load_collection_data(args.recipes)
        templates = classifier.load_templates(
            args.cache_dir / "catalog.json",
            args.cache_dir / "items",
            allowed_slugs=members,
            override_dir=args.overrides_dir,
        )
        detections = classifier.classify_inventory(image, box, templates)
        selected = collection_matches(detections, members, min_confidence=args.min_confidence)
        output = draw_highlights(image, selected, box)
    except (classifier.ClassificationError, cv2.error, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    if not cv2.imwrite(str(output_path), output):
        print("Error: could not write the highlighted image.", file=sys.stderr)
        return 2
    print(f"Wrote {output_path} with {len(selected)} cyan collection-item box(es).")
    if not selected:
        print("No detections met the conservative confidence threshold; no boxes were added.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
