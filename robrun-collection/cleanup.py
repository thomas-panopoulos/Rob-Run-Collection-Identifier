#!/usr/bin/env python3
"""Safe, recoverable screenshot cleanup (never permanently deletes files)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def _win_recycle(path: Path) -> tuple[bool, str]:
    import ctypes
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("wFunc", wintypes.UINT),
            ("pFrom", wintypes.LPCWSTR),
            ("pTo", wintypes.LPCWSTR),
            ("fFlags", ctypes.c_ushort),
            ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", ctypes.c_void_p),
            ("lpszProgressTitle", wintypes.LPCWSTR),
        ]

    FO_DELETE = 3
    FOF_SILENT = 0x0004
    FOF_NOCONFIRMATION = 0x0010
    FOF_ALLOWUNDO = 0x0040
    FOF_NOERRORUI = 0x0400

    op = SHFILEOPSTRUCTW()
    op.wFunc = FO_DELETE
    op.pFrom = str(path.resolve()) + "\0\0"
    op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
    result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if result == 0 and not op.fAnyOperationsAborted:
        return True, "Moved to Recycle Bin"
    return False, f"Recycle Bin failed (code {result})"


def _wsl_or_linux_trash(path: Path) -> tuple[bool, str]:
    # Prefer gio trash if available (standard freedesktop Trash)
    gio = shutil.which("gio")
    if gio:
        proc = subprocess.run([gio, "trash", str(path)], capture_output=True, text=True)
        if proc.returncode == 0:
            return True, "Moved to Trash"

    # If on WSL pointing at a Windows drive, avoid silently moving to Linux Trash
    if str(path).startswith("/mnt/"):
        return False, "Auto-recycle for Windows screenshots requires running the Windows .exe"

    # Fallback: move into XDG Trash (~/.local/share/Trash/files)
    trash_files = Path.home() / ".local" / "share" / "Trash" / "files"
    trash_files.mkdir(parents=True, exist_ok=True)
    dest = trash_files / path.name
    if dest.exists():
        dest = trash_files / f"{path.stem}-{int(path.stat().st_mtime)}{path.suffix}"
    shutil.move(str(path), str(dest))
    return True, "Moved to Trash"


def move_to_recycle_bin(path: Path) -> tuple[bool, str]:
    """Send a screenshot file (and its Steam thumbnail if present) to Recycle Bin / Trash."""
    if not path.is_file():
        return False, f"File not found: {path.name}"

    if os.name == "nt":
        ok, msg = _win_recycle(path)
        thumb = path.parent / "thumbnails" / path.name
        if ok and thumb.is_file():
            _win_recycle(thumb)
        return ok, msg

    ok, msg = _wsl_or_linux_trash(path)
    if ok:
        thumb = path.parent / "thumbnails" / path.name
        if thumb.is_file():
            _wsl_or_linux_trash(thumb)
    return ok, msg
