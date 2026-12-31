#!/usr/bin/env python3
"""Minimal local web UI that watches Steam F12 screenshots for ROB RUN collections."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import secrets
import hmac
import ipaddress
import sys
import threading
import time
import webbrowser
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import cv2
import numpy as np

import classifier
import cleanup
import highlight_collections
import steam_watcher

from rob_run.types import ClassificationError, InventoryBox, ItemMatch

if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent
    BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", ROOT))
else:
    ROOT = Path(__file__).resolve().parent
    BUNDLE_ROOT = ROOT

RECIPES_PATH = BUNDLE_ROOT / "data" / "collections.json"
CACHE_DIR = (ROOT / "cache" / "metaforge-rob-run") if (ROOT / "cache" / "metaforge-rob-run").is_dir() else (BUNDLE_ROOT / "cache" / "metaforge-rob-run")
OVERRIDES_DIR = (ROOT / "data" / "icon_overrides") if (ROOT / "data" / "icon_overrides").is_dir() else (BUNDLE_ROOT / "data" / "icon_overrides")

CELL_REF = 62.2
LATTICE_MIN = 0.28


def _shift(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(arr)
    h, w = arr.shape
    if 0 <= dx < w and 0 <= dy < h:
        out[: h - dy, : w - dx] = arr[dy:, dx:]
    return out


def _lattice_scores(ev: np.ndarray, eh: np.ndarray, scale: float, rows: int = 9, cols: int = 6) -> np.ndarray:
    pitch = CELL_REF * scale / 2.0
    kernel = np.ones((1, 5), np.uint8)
    ev_d = cv2.dilate(ev, kernel).astype(np.float32)
    eh_d = cv2.dilate(eh, kernel.T).astype(np.float32)
    tall = max(3, int(round(rows * pitch)))
    wide = max(3, int(round(cols * pitch)))
    vbox = cv2.boxFilter(ev_d, -1, (1, tall), normalize=True, borderType=cv2.BORDER_CONSTANT)
    hbox = cv2.boxFilter(eh_d, -1, (wide, 1), normalize=True, borderType=cv2.BORDER_CONSTANT)
    cy, cx = int(round(rows * pitch / 2)), int(round(cols * pitch / 2))
    on_v = sum(_shift(vbox, int(round(k * pitch)), cy) for k in range(cols + 1)) / (cols + 1)
    off_v = sum(_shift(vbox, int(round((k + 0.5) * pitch)), cy) for k in range(cols)) / cols
    on_h = sum(_shift(hbox, cx, int(round(j * pitch))) for j in range(rows + 1)) / (rows + 1)
    off_h = sum(_shift(hbox, cx, int(round((j + 0.5) * pitch))) for j in range(rows)) / rows
    return np.minimum(on_v - off_v, on_h - off_h)


def locate_inventory_boxes(image_bgr: np.ndarray) -> list[InventoryBox]:
    """Use the full image if already cropped to 6x9; otherwise locate all 6x9 grids (storage + bag)."""
    h, w = image_bgr.shape[:2]
    cell_w = w / classifier.COLUMNS
    cell_h = h / classifier.ROWS
    if abs(cell_w - cell_h) / max(cell_w, cell_h) <= 0.18:
        return [(0, 0, w, h)]

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 12, 32) > 0
    gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
    vertical = np.abs(gx) > np.abs(gy)
    ev = (edges & vertical).astype(np.uint8)
    eh = (edges & ~vertical).astype(np.uint8)
    hh, hw = h // 2, w // 2
    ev = ev[: hh * 2, : hw * 2].reshape(hh, 2, hw, 2).max(axis=(1, 3))
    eh = eh[: hh * 2, : hw * 2].reshape(hh, 2, hw, 2).max(axis=(1, 3))

    unit = h / 1080.0
    scales = [round(float(v), 3) for v in np.arange(max(0.45, unit * 0.6), min(3.2, unit * 1.75) + 0.001, 0.02)]
    best: tuple[float, float, np.ndarray, float] | None = None
    for scale in scales:
        scores = _lattice_scores(ev, eh, scale)
        top = float(scores.max())
        if best is None or top > best[0]:
            best = (top, scale, scores, CELL_REF * scale / 2.0)

    if best is None or best[0] < LATTICE_MIN:
        raise ClassificationError("Could not find a 6×9 inventory grid in this screenshot.")

    top, scale, scores, pitch = best
    peaks: list[tuple[int, int]] = []
    work = scores.copy()
    for _ in range(4):
        py, px = np.unravel_index(int(np.argmax(work)), work.shape)
        if float(work[py, px]) < max(LATTICE_MIN, top * 0.7):
            break
        peaks.append((int(px), int(py)))
        rx, ry = int(5.5 * pitch), int(4.0 * pitch)
        work[max(0, py - ry) : py + ry, max(0, px - rx) : px + rx] = -1.0

    # Rightmost strong peak is the bag; then check directly to its left for storage/container.
    bag_x, bag_y = max(peaks, key=lambda p: p[0])
    boxes: list[InventoryBox] = []

    left_peaks = [point for point in peaks if point[0] < bag_x]
    storage_peak = max(left_peaks, key=lambda point: point[0]) if left_peaks else None
    if storage_peak is not None:
        lx, ly = storage_peak[0] * 2, storage_peak[1] * 2
        gw = min(w - lx, round(6 * CELL_REF * scale))
        gh = min(h - ly, round(9 * CELL_REF * scale))
        if gw > 0 and gh > 0:
            boxes.append((lx, ly, gw, gh))
    else:
        cx_half = (bag_x * 2 - 415.0 * scale) / 2.0
        if cx_half >= 0:
            margin = max(4, int(round(0.35 * pitch)))
            sx1 = max(0, int(round(cx_half - margin)))
            sx2 = min(scores.shape[1], int(round(cx_half + margin)))
            sy1 = max(0, int(round(bag_y - margin)))
            sy2 = min(scores.shape[0], int(round(bag_y + margin)))
            if sx2 > sx1 and sy2 > sy1:
                sub = scores[sy1:sy2, sx1:sx2]
                cy_rel, cx_rel = np.unravel_index(int(np.argmax(sub)), sub.shape)
                if float(sub[cy_rel, cx_rel]) >= LATTICE_MIN:
                    lx = max(0, (sx1 + int(cx_rel)) * 2)
                    ly = max(0, (sy1 + int(cy_rel)) * 2)
                    gw = min(w - lx, round(6 * CELL_REF * scale))
                    gh = min(h - ly, round(9 * CELL_REF * scale))
                    boxes.append((lx, ly, gw, gh))

    bx = max(0, bag_x * 2)
    by = max(0, bag_y * 2)
    gw = min(w - bx, round(6 * CELL_REF * scale))
    gh = min(h - by, round(9 * CELL_REF * scale))
    boxes.append((bx, by, gw, gh))
    return boxes


def load_recipes(path: Path) -> tuple[list[dict[str, Any]], set[str], dict[str, list[str]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    recipes: list[dict[str, Any]] = []
    member_slugs: set[str] = set()
    recipes_for_slug: dict[str, list[str]] = {}
    for recipe in data.get("recipes", []):
        if not isinstance(recipe, dict) or not isinstance(recipe.get("id"), str):
            continue
        items = []
        for item in recipe.get("items", []):
            if isinstance(item, dict) and isinstance(item.get("slug"), str):
                slug = item["slug"]
                qty = int(item.get("quantity", 1))
                items.append({"slug": slug, "quantity": qty})
                member_slugs.add(slug)
                recipes_for_slug.setdefault(slug, []).append(recipe["id"])
        recipes.append(
            {
                "id": recipe["id"],
                "tier": str(recipe.get("tier", "basic")).lower(),
                "items": items,
            }
        )
    return recipes, member_slugs, recipes_for_slug


class AppState:
    def __init__(self, initial_folder: Path | None = None) -> None:
        self.lock = threading.Lock()
        self.recipes, self.members, self.recipes_for_slug = load_recipes(RECIPES_PATH)
        self.item_names, self.item_icons = self._load_item_meta()
        self.templates = classifier.load_templates(
            CACHE_DIR / "catalog.json",
            CACHE_DIR / "items",
            allowed_slugs=self.members,
            override_dir=OVERRIDES_DIR,
        )
        folders = steam_watcher.find_screenshot_folders()
        self.folder: Path | None = initial_folder or (folders[0] if folders else None)
        self.seen_files: dict[Path, tuple[int, int]] = {}
        self.last_discovery = 0.0
        if self.folder and self.folder.is_dir():
            self._prime_existing_screenshots(self.folder)
        self.auto_recycle = False
        self.status = "Watching Steam screenshots (press F12 in game)" if self.folder else "No Steam ROB RUN screenshot folder found yet"
        self.analysis: dict[str, Any] | None = None
        self.image_bytes: bytes = b""
        self.image_seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch_loop, daemon=True)
        self._thread.start()

    def _load_item_meta(self) -> tuple[dict[str, str], dict[str, str]]:
        try:
            catalog = json.loads((CACHE_DIR / "catalog.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}, {}
        names: dict[str, str] = {}
        icons: dict[str, str] = {}
        for item in catalog.get("items", []):
            if not isinstance(item, dict):
                continue
            slug = item.get("slug")
            if not isinstance(slug, str) or not slug:
                continue
            if isinstance(item.get("name"), str):
                names[slug] = item["name"]
            if isinstance(item.get("icon"), str):
                icons[slug] = item["icon"]
        return names, icons

    def resolve_icon_path(self, icon: str) -> Path | None:
        if not icon or "/" in icon or "\\" in icon or ".." in icon:
            return None
        for ext in (".png", ".webp"):
            override = OVERRIDES_DIR / f"{icon}{ext}"
            if override.is_file():
                return override
        cached = CACHE_DIR / "items" / f"{icon}.webp"
        return cached if cached.is_file() else None

    def stop(self) -> None:
        self._stop.set()

    def _prime_existing_screenshots(self, folder: Path) -> None:
        # Preserve the previous startup behaviour: analyze the latest existing
        # screenshot once, but don't treat the entire historical folder as new.
        shots = steam_watcher.list_screenshots(folder)
        for shot in shots[1:]:
            try:
                stat_result = shot.stat()
                self.seen_files[shot] = (stat_result.st_mtime_ns, stat_result.st_size)
            except OSError:
                continue

    def set_folder(self, folder: Path) -> None:
        with self.lock:
            self.folder = folder
            self.seen_files.clear()
            self._prime_existing_screenshots(folder)
            self.status = f"Watching {folder}"

    def _adopt_discovered_folder(self, folder: Path) -> Path | None:
        """Adopt an automatically discovered folder without replaying its history."""
        with self.lock:
            if self.folder is None:
                self.folder = folder
                self.seen_files.clear()
                self._prime_existing_screenshots(folder)
                self.status = f"Watching {folder}"
            return self.folder

    def set_status(self, message: str) -> None:
        with self.lock:
            self.status = message

    def set_auto_recycle(self, enabled: bool) -> None:
        with self.lock:
            self.auto_recycle = bool(enabled)
            self.status = "Auto-Recycle enabled (analyzed F12 shots move to Recycle Bin)" if self.auto_recycle else "Auto-Recycle disabled"

    def _build_collections(self, matches: list[ItemMatch]) -> list[dict[str, Any]]:
        found_slugs = {m.slug for m in matches}
        touched: list[dict[str, Any]] = []
        for recipe in self.recipes:
            recipe_slugs = {i["slug"] for i in recipe["items"]}
            if not (recipe_slugs & found_slugs):
                continue
            items_out = [
                {
                    "slug": i["slug"],
                    "name": self.item_names.get(i["slug"], i["slug"].replace("-", " ").title()),
                    "icon": self.item_icons.get(i["slug"], ""),
                    "quantity": i["quantity"],
                    "found": i["slug"] in found_slugs,
                }
                for i in recipe["items"]
            ]
            found_count = sum(1 for i in items_out if i["found"])
            touched.append(
                {
                    "id": recipe["id"],
                    "tier": recipe["tier"],
                    "found": found_count,
                    "total": len(items_out),
                    "complete": found_count == len(items_out),
                    "items": items_out,
                }
            )
        tier_rank = {"unique": 0, "rare": 1, "basic": 2}
        touched.sort(
            key=lambda c: (-(c["found"] / max(1, c["total"])), -c["found"], tier_rank.get(c["tier"], 3), c["id"])
        )
        return touched

    def analyze_image_bytes(self, raw: bytes, filename: str) -> dict[str, Any]:
        arr = np.frombuffer(raw, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            raise ClassificationError("Could not decode image file.")
        t0 = time.monotonic()
        boxes = locate_inventory_boxes(image)
        h, w = image.shape[:2]

        recipe_tiers = {r["id"]: r["tier"] for r in self.recipes}
        tier_priority = {"unique": 0, "rare": 1, "basic": 2}
        all_selected: list[ItemMatch] = []
        items_out = []
        for box in boxes:
            dets = classifier.classify_inventory(image, box, self.templates)
            selected = highlight_collections.collection_matches(dets, self.members, min_confidence=0.82)
            all_selected.extend(selected)
            gx, gy, gw, gh = box
            cell_w, cell_h = gw / classifier.COLUMNS, gh / classifier.ROWS
            for m in selected:
                rids = self.recipes_for_slug.get(m.slug, [])
                best_tier = min(
                    (recipe_tiers.get(rid, "basic") for rid in rids),
                    key=lambda t: tier_priority.get(t, 3),
                    default="basic",
                )
                items_out.append(
                    {
                        **asdict(m),
                        "tier": best_tier,
                        "collections": rids,
                        "px": [
                            gx + round(m.column * cell_w),
                            gy + round(m.row * cell_h),
                            round(m.width_cells * cell_w),
                            round(m.height_cells * cell_h),
                        ],
                    }
                )

        elapsed_ms = round((time.monotonic() - t0) * 1000)
        ok, encoded = cv2.imencode(".png", image)
        png_bytes = encoded.tobytes() if ok else raw
        collections = self._build_collections(all_selected)

        with self.lock:
            self.image_seq += 1
            self.image_bytes = png_bytes
            self.analysis = {
                "id": self.image_seq,
                "filename": filename,
                "timestamp": time.strftime("%H:%M:%S"),
                "elapsed_ms": elapsed_ms,
                "image_w": w,
                "image_h": h,
                "grid_box": list(boxes[-1]),
                "grid_boxes": [list(b) for b in boxes],
                "items": items_out,
                "collections": collections,
            }
            self.status = f"Analyzed {filename} ({len(items_out)} items across {len(boxes)} grid(s), {len(collections)} collections, {elapsed_ms} ms)"
            return self.analysis

    def reanalyze_latest(self) -> dict[str, Any] | None:
        with self.lock:
            folder = self.folder
            current_bytes = self.image_bytes
            current_name = self.analysis["filename"] if self.analysis else "screenshot.png"
        if folder and folder.is_dir():
            shots = steam_watcher.list_screenshots(folder)
            if shots:
                p = shots[0]
                result = self.analyze_image_bytes(p.read_bytes(), p.name)
                return result
        if current_bytes:
            return self.analyze_image_bytes(current_bytes, current_name)
        return None

    def _watch_loop(self) -> None:
        while not self._stop.wait(0.5):
            with self.lock:
                folder = self.folder
            now = time.monotonic()
            if folder is None and now - self.last_discovery >= 3.0:
                self.last_discovery = now
                discovered = steam_watcher.find_screenshot_folders()
                if discovered:
                    folder = self._adopt_discovered_folder(discovered[0])
                    with self.lock:
                        folder = self.folder
            if folder is None or not folder.is_dir():
                continue

            # list_screenshots is newest-first; reverse it so bursts are handled oldest-first.
            for shot in reversed(steam_watcher.list_screenshots(folder)):
                try:
                    stat_before = shot.stat()
                    signature = (stat_before.st_mtime_ns, stat_before.st_size)
                except OSError:
                    continue
                if signature[1] <= 0:
                    continue
                with self.lock:
                    if self.seen_files.get(shot) == signature:
                        continue

                stable_read = False
                try:
                    # Steam can expose the directory entry before the image is fully flushed.
                    time.sleep(0.12)
                    stat_after = shot.stat()
                    if (stat_after.st_mtime_ns, stat_after.st_size) != signature:
                        continue
                    raw = shot.read_bytes()
                    if len(raw) != signature[1]:
                        continue
                    stable_read = True
                    self.analyze_image_bytes(raw, shot.name)
                    with self.lock:
                        self.seen_files[shot] = signature
                        should_recycle = self.auto_recycle
                    if should_recycle:
                        ok, msg = cleanup.move_to_recycle_bin(shot)
                        with self.lock:
                            self.status = f"{self.status} · {msg}"
                            if ok:
                                self.seen_files.pop(shot, None)
                except Exception as err:
                    with self.lock:
                        if stable_read:
                            # Don't repeatedly decode a permanently invalid screenshot.
                            # A later write changes the signature and will still be retried.
                            self.seen_files[shot] = signature
                        self.status = f"Error reading {shot.name}: {err}"

            # Drop stale entries so the signature map stays bounded as Steam rotates screenshots.
            with self.lock:
                present = set(steam_watcher.list_screenshots(folder))
                self.seen_files = {path: sig for path, sig in self.seen_files.items() if path in present}

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "watching": bool(self.folder and self.folder.is_dir()),
                "folder": str(self.folder) if self.folder else "",
                "auto_recycle": self.auto_recycle,
                "status": self.status,
                "analysis": self.analysis,
            }


HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ROB RUN · Collection Scanner</title>
<style>
  :root {
    --bg: #0f1115;
    --panel: #171a21;
    --card: #1e222b;
    --line: #2a303c;
    --text: #e6e9ef;
    --muted: #8b93a5;
    --basic: #34d399;
    --rare: #a78bfa;
    --unique: #fbbf24;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font: 14px/1.4 system-ui, -apple-system, Segoe UI, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--line);
    flex-wrap: wrap;
  }
  .brand { font-weight: 700; letter-spacing: .02em; font-size: 15px; }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    background: var(--card);
    border: 1px solid var(--line);
    color: var(--muted);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: #64748b; }
  .dot.on { background: var(--basic); box-shadow: 0 0 8px var(--basic); }
  .spacer { flex: 1; }
  button, .btn {
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 13px;
    cursor: pointer;
  }
  button:hover, .btn:hover { border-color: #4b5563; }
  main {
    flex: 1;
    min-height: 0;
    display: grid;
    grid-template-columns: minmax(360px, 1.25fr) minmax(380px, 1.05fr);
    gap: 14px;
    padding: 14px;
  }
  .pane {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 12px;
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }
  .pane-head {
    padding: 10px 14px;
    border-bottom: 1px solid var(--line);
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
  }
  .stage {
    flex: 1;
    min-height: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 12px;
    position: relative;
  }
  .stage.drag { outline: 2px dashed var(--basic); outline-offset: -8px; }
  .img-wrap {
    position: relative;
    max-width: 100%;
    max-height: 100%;
    display: inline-block;
    line-height: 0;
  }
  .img-wrap img {
    max-width: 100%;
    max-height: calc(100vh - 140px);
    border-radius: 6px;
    display: block;
  }
  .overlay {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: auto;
  }
  .box {
    fill: transparent;
    stroke-width: 3;
    transition: fill .12s, opacity .12s, stroke-width .12s;
    cursor: pointer;
  }
  .box.basic { stroke: var(--basic); }
  .box.rare { stroke: var(--rare); }
  .box.unique { stroke: var(--unique); }
  .box.dim { opacity: .22; }
  .box.active { stroke-width: 5; fill: rgba(255,255,255,.10); }
  .empty {
    color: var(--muted);
    text-align: center;
    max-width: 340px;
    line-height: 1.5;
  }
  .list {
    flex: 1;
    overflow-y: auto;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 14px 15px;
    transition: border-color .12s, opacity .12s;
  }
  .card.dim { opacity: .35; }
  .card.active { border-color: #64748b; }
  .card-top {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
  }
  .tier {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    padding: 3px 8px;
    border-radius: 5px;
    color: #0f1115;
  }
  .tier.basic { background: var(--basic); }
  .tier.rare { background: var(--rare); }
  .tier.unique { background: var(--unique); }
  .cid { font-weight: 600; font-size: 15px; }
  .ratio { margin-left: auto; font-size: 14px; font-weight: 600; color: var(--muted); }
  .bar {
    height: 7px;
    border-radius: 99px;
    background: #2b313e;
    overflow: hidden;
    margin-bottom: 12px;
  }
  .bar > i { display: block; height: 100%; }
  .bar.basic > i { background: var(--basic); }
  .bar.rare > i { background: var(--rare); }
  .bar.unique > i { background: var(--unique); }
  .chips {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(105px, 1fr));
    gap: 8px;
    width: 100%;
  }
  .chip {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    gap: 6px;
    font-size: 12px;
    line-height: 1.25;
    padding: 10px 8px;
    border-radius: 10px;
    border: 1px solid var(--line);
    color: var(--muted);
    background: #161920;
    min-height: 92px;
  }
  .chip img {
    width: 48px;
    height: 48px;
    object-fit: contain;
    opacity: .4;
    filter: grayscale(.55);
    flex-shrink: 0;
  }
  .chip.found {
    color: var(--text);
    border-color: #4b5563;
    background: #252b37;
  }
  .chip.found img {
    opacity: 1;
    filter: none;
  }
  .status {
    padding: 6px 16px;
    font-size: 12px;
    color: var(--muted);
    border-top: 1px solid var(--line);
    background: var(--panel);
  }
  @media (max-width: 820px) {
    main { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<header>
  <span class="brand">ROB RUN Collections</span>
  <span class="pill"><span id="dot" class="dot"></span><span id="watchLabel">Idle</span></span>
  <span class="spacer"></span>
  <label class="pill" style="cursor:pointer;color:var(--text)" title="Move analyzed F12 screenshots to the Recycle Bin">
    <input id="recycleChk" type="checkbox" style="margin:0;accent-color:var(--basic)">
    Auto-Recycle
  </label>
  <button id="folderBtn">Steam Folder…</button>
  <label class="btn">Open Image<input id="fileInput" type="file" accept="image/*" hidden></label>
  <button id="reBtn">Re-scan</button>
</header>

<main>
  <section class="pane">
    <div class="pane-head">
      <span id="imgTitle">No screenshot loaded</span>
      <span id="imgMeta"></span>
    </div>
    <div id="stage" class="stage">
      <div class="empty">
        Press <b>F12</b> in ROB RUN to analyze your Steam screenshot automatically,
        or drop an image here / click <b>Open Image</b>.
      </div>
    </div>
  </section>

  <section class="pane">
    <div class="pane-head">
      <span>Collections</span>
      <span id="collCount">0</span>
    </div>
    <div id="collList" class="list">
      <div class="empty" style="margin:auto">Matched collections will appear here.</div>
    </div>
  </section>
</main>

<div id="status" class="status">Starting…</div>

<script>
const CSRF_TOKEN = "__CSRF_TOKEN__";
let lastId = null;
let lastFolder = "";
let activeSlugs = new Set();
let activeColls = new Set();
let currentData = null;
let stickyError = null;

function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}

function applyHighlight() {
  const hasFilter = activeSlugs.size > 0 || activeColls.size > 0;
  document.querySelectorAll(".box").forEach(el => {
    const slug = el.dataset.slug;
    const cols = el.dataset.cols.split(",");
    const hit = activeSlugs.has(slug) || cols.some(c => activeColls.has(c));
    el.classList.toggle("active", hasFilter && hit);
    el.classList.toggle("dim", hasFilter && !hit);
  });
  document.querySelectorAll(".card").forEach(el => {
    const id = el.dataset.id;
    const slugs = el.dataset.slugs.split(",");
    const hit = activeColls.has(id) || slugs.some(s => activeSlugs.has(s));
    el.classList.toggle("active", hasFilter && hit);
    el.classList.toggle("dim", hasFilter && !hit);
  });
}

function render(data) {
  currentData = data;
  document.getElementById("imgTitle").textContent = `${data.filename} (${data.timestamp})`;
  document.getElementById("imgMeta").textContent = `${data.items.length} items · ${data.elapsed_ms} ms`;
  document.getElementById("collCount").textContent = `${data.collections.length}`;

  const stage = document.getElementById("stage");
  const rects = data.items.map(it => {
    const [x, y, w, h] = it.px;
    const cols = it.collections.join(",");
    return `<rect class="box ${esc(it.tier)}" x="${x}" y="${y}" width="${w}" height="${h}" rx="4"
      data-slug="${esc(it.slug)}" data-cols="${esc(cols)}">
      <title>${esc(it.name)} (${Math.round(it.confidence * 100)}%) · ${esc(cols)}</title>
    </rect>`;
  }).join("");
  stage.innerHTML = `<div class="img-wrap">
    <img src="/api/image/${data.id}" alt="screenshot">
    <svg class="overlay" viewBox="0 0 ${data.image_w} ${data.image_h}" preserveAspectRatio="xMidYMid meet">${rects}</svg>
  </div>`;

  stage.querySelectorAll(".box").forEach(el => {
    el.addEventListener("mouseenter", () => {
      activeSlugs = new Set([el.dataset.slug]);
      activeColls = new Set(el.dataset.cols.split(",").filter(Boolean));
      applyHighlight();
    });
    el.addEventListener("mouseleave", () => {
      activeSlugs.clear(); activeColls.clear(); applyHighlight();
    });
  });

  const list = document.getElementById("collList");
  if (!data.collections.length) {
    list.innerHTML = `<div class="empty" style="margin:auto">No collection items found.</div>`;
    return;
  }
  list.innerHTML = data.collections.map(c => {
    const pct = Math.round((c.found / Math.max(1, c.total)) * 100);
    const slugs = c.items.map(i => i.slug).join(",");
    const chips = c.items.map(i => {
      const img = i.icon ? `<img src="/api/icon/${encodeURIComponent(i.icon)}" alt="">` : "";
      return `<span class="chip ${i.found ? "found" : ""}">${img}${esc(i.name)}${i.quantity > 1 ? ` ×${i.quantity}` : ""}</span>`;
    }).join("");
    return `<div class="card" data-id="${esc(c.id)}" data-slugs="${esc(slugs)}">
      <div class="card-top">
        <span class="tier ${esc(c.tier)}">${esc(c.tier)}</span>
        <span class="ratio">${c.found}/${c.total}</span>
      </div>
      <div class="bar ${esc(c.tier)}"><i style="width:${pct}%"></i></div>
      <div class="chips">${chips}</div>
    </div>`;
  }).join("");

  list.querySelectorAll(".card").forEach(el => {
    el.addEventListener("mouseenter", () => {
      activeSlugs.clear();
      activeColls = new Set([el.dataset.id]);
      applyHighlight();
    });
    el.addEventListener("mouseleave", () => {
      activeSlugs.clear(); activeColls.clear(); applyHighlight();
    });
  });
}

async function poll() {
  try {
    const res = await fetch("/api/state");
    const st = await res.json();
    lastFolder = st.folder || "";
    document.getElementById("dot").classList.toggle("on", st.watching);
    document.getElementById("watchLabel").textContent = st.watching ? "Watching F12" : "No folder";
    document.getElementById("recycleChk").checked = Boolean(st.auto_recycle);
    if (st.analysis && st.analysis.id !== lastId) {
      lastId = st.analysis.id;
      stickyError = null;
      render(st.analysis);
    }
    document.getElementById("status").textContent = stickyError || st.status;
  } catch (e) {}
}

async function uploadFile(file) {
  stickyError = null;
  document.getElementById("status").textContent = `Analyzing ${file.name}…`;
  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "X-Filename": encodeURIComponent(file.name), "X-CSRF-Token": CSRF_TOKEN },
      body: file,
    });
    const out = await res.json();
    if (!res.ok) {
      stickyError = out.error || "Analysis failed";
      document.getElementById("status").textContent = stickyError;
      return;
    }
    lastId = out.id;
    render(out);
    poll();
  } catch (error) {
    stickyError = `Upload failed: ${error.message || "connection error"}`;
    document.getElementById("status").textContent = stickyError;
  }
}

document.getElementById("fileInput").addEventListener("change", e => {
  const file = e.target.files[0];
  if (file) uploadFile(file);
  e.target.value = "";
});
document.getElementById("recycleChk").addEventListener("change", async e => {
  try {
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRF-Token": CSRF_TOKEN },
      body: JSON.stringify({ auto_recycle: e.target.checked }),
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || "Could not update Auto-Recycle");
    stickyError = null;
  } catch (error) {
    stickyError = `Settings failed: ${error.message || "connection error"}`;
  }
  poll();
});
document.getElementById("reBtn").addEventListener("click", async () => {
  const btn = document.getElementById("reBtn");
  btn.disabled = true;
  stickyError = null;
  document.getElementById("status").textContent = "Scanning latest screenshot…";
  try {
    const res = await fetch("/api/reanalyze", { method: "POST", headers: { "X-CSRF-Token": CSRF_TOKEN } });
    const out = await res.json();
    if (!res.ok) {
      stickyError = out.error || "Re-scan failed";
      document.getElementById("status").textContent = stickyError;
      return;
    }
    if (out.id) {
      lastId = out.id;
      render(out);
    }
    poll();
  } catch (error) {
    stickyError = `Re-scan failed: ${error.message || "connection error"}`;
    document.getElementById("status").textContent = stickyError;
  } finally {
    btn.disabled = false;
  }
});
document.getElementById("folderBtn").addEventListener("click", async () => {
  const next = prompt("Steam screenshot folder path:", lastFolder);
  if (!next || !next.trim()) return;
  try {
    const res = await fetch("/api/folder", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRF-Token": CSRF_TOKEN },
      body: JSON.stringify({ folder: next }),
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || "Could not select screenshot folder");
    stickyError = null;
  } catch (error) {
    stickyError = `Folder change failed: ${error.message || "connection error"}`;
  }
  poll();
});

const stage = document.getElementById("stage");
["dragenter","dragover"].forEach(ev => stage.addEventListener(ev, e => {
  e.preventDefault(); stage.classList.add("drag");
}));
["dragleave","drop"].forEach(ev => stage.addEventListener(ev, e => {
  e.preventDefault(); stage.classList.remove("drag");
}));
stage.addEventListener("drop", e => {
  const f = e.dataTransfer.files[0];
  if (f) uploadFile(f);
});

poll();
setInterval(poll, 700);
</script>
</body>
</html>
"""


def make_handler(state: AppState) -> type[BaseHTTPRequestHandler]:
    csrf_token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _local_request(self) -> bool:
            expected_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            try:
                peer_is_local = ipaddress.ip_address(self.client_address[0]).is_loopback
            except ValueError:
                peer_is_local = False
            return peer_is_local and self.headers.get("Host", "").lower() in expected_hosts

        def do_GET(self) -> None:
            if not self._local_request():
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML.replace("__CSRF_TOKEN__", csrf_token).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/state":
                self._json(HTTPStatus.OK, state.snapshot())
                return
            if self.path.startswith("/api/icon/"):
                icon_name = self.path.removeprefix("/api/icon/").split("?", 1)[0]
                icon_path = state.resolve_icon_path(icon_name)
                if icon_path is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                ctype = mimetypes.guess_type(str(icon_path))[0] or "image/webp"
                data = icon_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "max-age=3600")
                self.end_headers()
                self.wfile.write(data)
                return
            if self.path.startswith("/api/image/"):
                with state.lock:
                    data = state.image_bytes
                if not data:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            origin = self.headers.get("Origin", "")
            allowed_origins = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
            supplied_token = self.headers.get("X-CSRF-Token", "")
            if (not self._local_request() or origin not in allowed_origins or not hmac.compare_digest(supplied_token, csrf_token)):
                self._json(HTTPStatus.FORBIDDEN, {"error": "Request origin could not be verified."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return
            if length < 0 or length > 25 * 1024 * 1024:
                self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Request body is too large."})
                return
            raw = self.rfile.read(length) if length > 0 else b""
            if self.path == "/api/analyze":
                try:
                    name = unquote(self.headers.get("X-Filename", "screenshot.png"), encoding="utf-8", errors="strict")
                except (UnicodeError, ValueError):
                    name = "screenshot.png"
                try:
                    result = state.analyze_image_bytes(raw, name)
                except Exception as err:
                    message = f"Analysis failed: {err}"
                    state.set_status(message)
                    self._json(HTTPStatus.BAD_REQUEST, {"error": message})
                    return
                self._json(HTTPStatus.OK, result)
                return
            if self.path == "/api/reanalyze":
                try:
                    result = state.reanalyze_latest()
                    if result is None:
                        raise ClassificationError("No screenshot is available to re-scan yet.")
                except Exception as err:
                    message = f"Re-scan failed: {err}"
                    state.set_status(message)
                    self._json(HTTPStatus.BAD_REQUEST, {"error": message})
                    return
                self._json(HTTPStatus.OK, result)
                return
            if self.path == "/api/settings":
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON"})
                    return
                if not isinstance(payload, dict):
                    self._json(HTTPStatus.BAD_REQUEST, {"error": "Settings must be a JSON object."})
                    return
                if "auto_recycle" in payload:
                    if not isinstance(payload["auto_recycle"], bool):
                        self._json(HTTPStatus.BAD_REQUEST, {"error": "auto_recycle must be true or false."})
                        return
                    state.set_auto_recycle(payload["auto_recycle"])
                self._json(HTTPStatus.OK, state.snapshot())
                return
            if self.path == "/api/folder":
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError
                    folder_text = payload.get("folder")
                    if not isinstance(folder_text, str) or not folder_text.strip():
                        self._json(HTTPStatus.BAD_REQUEST, {"error": "Choose a non-empty screenshot folder path."})
                        return
                    folder = Path(folder_text.strip()).expanduser()
                    if not folder.is_dir():
                        self._json(HTTPStatus.BAD_REQUEST, {"error": "That folder does not exist or is not a directory."})
                        return
                except (UnicodeError, ValueError, TypeError):
                    self._json(HTTPStatus.BAD_REQUEST, {"error": "Invalid folder request."})
                    return
                state.set_folder(folder)
                self._json(HTTPStatus.OK, state.snapshot())
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="ROB RUN Collection Scanner MVP UI")
    parser.add_argument("--folder", help="Steam ROB RUN screenshots folder override")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")

    initial_folder = None
    if args.folder is not None:
        if not args.folder.strip():
            parser.error("--folder must not be blank.")
        initial_folder = Path(args.folder).expanduser()
        if not initial_folder.is_dir():
            parser.error("--folder must point to an existing directory.")

    try:
        state = AppState(initial_folder=initial_folder)
    except Exception as err:
        print(f"Could not start: item icons or data are missing/invalid. Run 'python sync_images.py' first. ({type(err).__name__})", file=sys.stderr)
        return 1
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    except OSError as err:
        state.stop()
        if getattr(err, "winerror", None) == 10048 or getattr(err, "errno", None) in (48, 98, 10048):
            print(f"Could not start: port {args.port} is already in use. Try --port {args.port + 1}.", file=sys.stderr)
        else:
            print(f"Could not start local server: {type(err).__name__}.", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{args.port}/"
    print(f"ROB RUN Collection Scanner running at {url}")
    if state.folder:
        print(f"Watching Steam screenshots: {state.folder}")
    else:
        print("No Steam ROB RUN screenshot folder auto-detected; use 'Steam Folder…' or 'Open Image' in the UI.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
