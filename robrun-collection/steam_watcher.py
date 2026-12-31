#!/usr/bin/env python3
"""Minimal Steam screenshot folder discovery and polling for ROB RUN (app 4262460)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

ROB_RUN_APP_ID = "4262460"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def candidate_steam_roots() -> list[Path]:
    """Return likely Steam installation roots across Linux, WSL, and Windows."""
    roots: list[Path] = []
    home = Path.home()
    roots.extend([
        home / ".local" / "share" / "Steam",
        home / ".steam" / "steam",
        home / ".steam" / "root",
        home / ".var" / "app" / "com.valvesoftware.Steam" / ".local" / "share" / "Steam",
    ])

    if os.name == "nt":
        try:
            import winreg  # type: ignore[import-not-found]
            for hive, subkey, value_name in (
                (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
            ):
                try:
                    with winreg.OpenKey(hive, subkey) as key:
                        val, _ = winreg.QueryValueEx(key, value_name)
                        if isinstance(val, str) and val:
                            roots.append(Path(val))
                except OSError:
                    continue
        except ImportError:
            pass

    for env_name in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        value = os.environ.get(env_name)
        if value:
            roots.append(Path(value) / "Steam")
    roots.extend([Path("/mnt/c/Program Files (x86)/Steam"), Path("/mnt/c/Program Files/Steam")])

    seen: set[Path] = set()
    unique: list[Path] = []
    for root in roots:
        resolved = root.expanduser()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def find_screenshot_folders(extra_roots: Iterable[Path] = ()) -> list[Path]:
    """Find all existing Steam ROB RUN screenshot directories, newest activity first."""
    matches: list[tuple[float, Path]] = []
    seen: set[Path] = set()
    for root in (*extra_roots, *candidate_steam_roots()):
        userdata = root / "userdata"
        if not userdata.is_dir():
            continue
        try:
            accounts = list(userdata.iterdir())
        except OSError:
            continue
        for account_dir in accounts:
            shots = account_dir / "760" / "remote" / ROB_RUN_APP_ID / "screenshots"
            if not shots.is_dir():
                continue
            try:
                resolved = shots.resolve()
            except OSError:
                resolved = shots
            if resolved in seen:
                continue
            seen.add(resolved)
            newest = latest_screenshot_mtime(shots)
            matches.append((newest, shots))
    matches.sort(key=lambda item: item[0], reverse=True)
    return [path for _, path in matches]


def latest_screenshot_mtime(folder: Path) -> float:
    newest = 0.0
    for path in list_screenshots(folder):
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    return newest


def list_screenshots(folder: Path) -> list[Path]:
    """List readable screenshot entries, newest first; tolerate files disappearing during polling."""
    try:
        entries = list(folder.iterdir())
    except OSError:
        return []

    files: list[tuple[float, Path]] = []
    for entry in entries:
        try:
            if entry.is_file() and entry.suffix.lower() in IMAGE_SUFFIXES:
                files.append((entry.stat().st_mtime, entry))
        except OSError:
            # Steam may still be writing or replacing screenshots while we poll.
            continue
    files.sort(key=lambda item: item[0], reverse=True)
    return [path for _, path in files]
