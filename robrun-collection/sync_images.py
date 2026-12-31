#!/usr/bin/env python3
"""Cache ROB RUN item icons listed by MetaForge's documented API.

This utility only contacts the fixed MetaForge API and static image hosts. It
never reads game files, captures the screen, or modifies files outside its cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
import time
import urllib.error
import http.client
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

API_URL = "https://metaforge.app/api/rob-run/items"
STATIC_ROOT = "https://static.metaforge.app/rob-run/items/"
API_HOST = "metaforge.app"
STATIC_HOST = "static.metaforge.app"
USER_AGENT = "RobRunCollectionHelper/0.1 (local image cache)"
API_TTL_SECONDS = 24 * 60 * 60
IMAGE_REVALIDATE_SECONDS = 7 * 24 * 60 * 60
MAX_CATALOG_BYTES = 32 * 1024 * 1024
MAX_IMAGE_BYTES = 12 * 1024 * 1024
ICON_NAME = re.compile(r"^[A-Za-z0-9_-]{1,160}$")
STATE_VERSION = 1
API_KEY_FILE = Path(__file__).with_name("api.txt")


class SyncError(Exception):
    """A safe, user-displayable synchronization error."""


class AllowlistedRedirects(urllib.request.HTTPRedirectHandler):
    """Reject redirects off the expected HTTPS host."""

    def __init__(self, allowed_hosts: set[str]) -> None:
        super().__init__()
        self.allowed_hosts = allowed_hosts

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        parsed = urlparse(newurl)
        if parsed.scheme != "https" or parsed.hostname not in self.allowed_hosts:
            raise SyncError("A remote server attempted an untrusted redirect; refusing it.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def opener_for(host: str) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(AllowlistedRedirects({host}))


def read_bounded(response: Any, limit: int) -> bytes:
    data = response.read(limit + 1)
    if len(data) > limit:
        raise SyncError(f"Response exceeded the configured {limit:,}-byte limit.")
    return data


def request(
    url: str,
    host: str,
    headers: dict[str, str],
    max_bytes: int,
) -> tuple[int, bytes, Message]:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != host:
        raise SyncError("Refusing a URL outside the configured HTTPS host allowlist.")

    request_headers = {"User-Agent": USER_AGENT, **headers}
    req = urllib.request.Request(url, headers=request_headers)
    opener = opener_for(host)
    try:
        with opener.open(req, timeout=20) as response:
            final = urlparse(response.geturl())
            if final.scheme != "https" or final.hostname != host:
                raise SyncError("The final response URL was outside the host allowlist.")
            return response.status, read_bounded(response, max_bytes), response.headers
    except urllib.error.HTTPError as error:
        if error.code == 304:
            return 304, b"", error.headers
        retry_after = error.headers.get("Retry-After")
        detail = f"HTTP {error.code}"
        if retry_after:
            detail += f" (Retry-After: {retry_after})"
        raise SyncError(f"Request failed: {detail}.") from None
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as error:
        reason = getattr(error, "reason", error)
        # HTTPException includes IncompleteRead and RemoteDisconnected, which can
        # occur when a server closes a connection during a response body.
        detail = str(reason) or type(error).__name__
        raise SyncError(f"Network request failed: {detail}.") from None


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    except BaseException:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    encoded = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    atomic_write(path, encoded)


def now_seconds() -> int:
    return int(time.time())


def fresh_enough(timestamp: Any, interval: int, now: int) -> bool:
    return isinstance(timestamp, int) and 0 <= now - timestamp < interval


def read_cached_catalog(path: Path) -> dict[str, Any] | None:
    catalog = load_json(path)
    if not catalog or not isinstance(catalog.get("items"), list):
        return None
    return catalog


def load_api_key() -> str | None:
    """Load a key from the environment, or a private local api.txt file."""
    from_environment = os.environ.get("METAFORGE_API_KEY", "").strip()
    if from_environment:
        return from_environment

    try:
        if API_KEY_FILE.is_symlink():
            raise SyncError("api.txt must be a regular local file, not a symlink.")
        file_stat = API_KEY_FILE.stat()
        if os.name != "nt" and stat.S_IMODE(file_stat.st_mode) & 0o077:
            raise SyncError("api.txt permissions are too open; restrict it to your user (chmod 600 api.txt).")
        key = API_KEY_FILE.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as error:
        raise SyncError(f"Could not read the local API key file ({error.__class__.__name__}).") from None

    if not key:
        return None
    if "\n" in key or "\r" in key:
        raise SyncError("api.txt must contain one API key on a single line.")
    return key


def fetch_catalog(cache_dir: Path, state: dict[str, Any], force: bool) -> tuple[dict[str, Any], bool]:
    catalog_path = cache_dir / "catalog.json"
    cached_catalog = read_cached_catalog(catalog_path)
    catalog_state = state.get("catalog", {})
    if not isinstance(catalog_state, dict):
        catalog_state = {}

    now = now_seconds()
    if cached_catalog and not force and fresh_enough(catalog_state.get("checked_at"), API_TTL_SECONDS, now):
        return cached_catalog, False

    headers: dict[str, str] = {}
    if cached_catalog:
        if isinstance(catalog_state.get("etag"), str):
            headers["If-None-Match"] = catalog_state["etag"]
        if isinstance(catalog_state.get("last_modified"), str):
            headers["If-Modified-Since"] = catalog_state["last_modified"]

    api_key = load_api_key()
    if api_key:
        headers["X-API-Key"] = api_key

    try:
        status, body, response_headers = request(API_URL, API_HOST, headers, MAX_CATALOG_BYTES)
        if status == 304:
            if cached_catalog is None:
                raise SyncError("The API returned 304, but no usable local catalog exists.")
            catalog = cached_catalog
            changed = False
        else:
            try:
                catalog = json.loads(body)
            except (UnicodeError, json.JSONDecodeError):
                raise SyncError("The API response was not valid JSON.") from None
            if not isinstance(catalog, dict) or not isinstance(catalog.get("items"), list):
                raise SyncError("The API response did not contain the expected items list.")
            changed = True
            atomic_write_json(catalog_path, catalog)

        state["catalog"] = {
            "checked_at": now,
            "etag": response_headers.get("ETag") or catalog_state.get("etag"),
            "last_modified": response_headers.get("Last-Modified") or catalog_state.get("last_modified"),
        }
        atomic_write_json(cache_dir / "manifest.json", state)
        return catalog, changed
    except SyncError as error:
        if cached_catalog:
            print(f"Warning: {error} Using the cached catalog.", file=sys.stderr)
            return cached_catalog, False
        raise


def icons_from_catalog(catalog: dict[str, Any]) -> dict[str, list[str]]:
    icons: dict[str, list[str]] = {}
    for item in catalog["items"]:
        if not isinstance(item, dict):
            continue
        icon = item.get("icon")
        slug = item.get("slug")
        if not isinstance(icon, str) or not ICON_NAME.fullmatch(icon):
            continue
        if isinstance(slug, str):
            icons.setdefault(icon, []).append(slug)
        else:
            icons.setdefault(icon, [])
    if not icons:
        raise SyncError("No valid item icon names were found in the catalog.")
    return icons


def valid_webp(data: bytes) -> bool:
    return len(data) >= 16 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download_icon(cache_dir: Path, icon: str, previous: dict[str, Any], force: bool) -> tuple[bool, dict[str, Any]]:
    url = f"{STATIC_ROOT}{icon}.webp"
    image_path = cache_dir / "items" / f"{icon}.webp"
    old_record = previous.get(icon, {})
    if not isinstance(old_record, dict):
        old_record = {}

    exists = image_path.is_file()
    now = now_seconds()
    if exists and not force and fresh_enough(old_record.get("checked_at"), IMAGE_REVALIDATE_SECONDS, now):
        return False, old_record

    headers: dict[str, str] = {}
    if exists:
        if isinstance(old_record.get("etag"), str):
            headers["If-None-Match"] = old_record["etag"]
        if isinstance(old_record.get("last_modified"), str):
            headers["If-Modified-Since"] = old_record["last_modified"]

    status, body, response_headers = request(url, STATIC_HOST, headers, MAX_IMAGE_BYTES)
    if status == 304:
        if not exists:
            raise SyncError(f"Server returned 304 for missing cached icon {icon}.")
        record = {
            **old_record,
            "url": url,
            "checked_at": now,
            "etag": response_headers.get("ETag") or old_record.get("etag"),
            "last_modified": response_headers.get("Last-Modified") or old_record.get("last_modified"),
        }
        return False, record

    if not valid_webp(body):
        raise SyncError(f"Downloaded icon {icon} was not a valid WebP file; cache was left unchanged.")

    digest = sha256(body)
    changed = not exists or old_record.get("sha256") != digest
    if exists and not changed:
        try:
            changed = sha256(image_path.read_bytes()) != digest
        except OSError:
            changed = True
    if changed:
        atomic_write(image_path, body)

    record = {
        "url": url,
        "checked_at": now,
        "etag": response_headers.get("ETag"),
        "last_modified": response_headers.get("Last-Modified"),
        "sha256": digest,
    }
    return changed, record


def sync(cache_dir: Path, force: bool) -> int:
    cache_dir.mkdir(parents=True, exist_ok=True)
    state = load_json(cache_dir / "manifest.json") or {}
    if state.get("version") != STATE_VERSION:
        state = {"version": STATE_VERSION, "catalog": {}, "images": {}}
    if not isinstance(state.get("images"), dict):
        state["images"] = {}

    catalog, catalog_changed = fetch_catalog(cache_dir, state, force)
    icon_slugs = icons_from_catalog(catalog)
    image_records: dict[str, Any] = state["images"]
    changed_count = 0
    failed_count = 0
    print(f"Catalog: {len(catalog['items'])} item records; {len(icon_slugs)} unique icons.")
    if catalog_changed:
        print("Catalog cache updated.")

    for index, icon in enumerate(sorted(icon_slugs), start=1):
        try:
            changed, record = download_icon(cache_dir, icon, image_records, force)
            image_records[icon] = record
            if changed:
                changed_count += 1
                status = "downloaded/updated"
            else:
                status = "unchanged"
            if status != "unchanged":
                print(f"[{index}/{len(icon_slugs)}] {icon}: {status}")
        except SyncError as error:
            failed_count += 1
            print(f"[{index}/{len(icon_slugs)}] {icon}: {error}", file=sys.stderr)
        atomic_write_json(cache_dir / "manifest.json", state)

    print(f"Icons updated: {changed_count}; errors: {failed_count}.")
    print(f"Local cache: {cache_dir.resolve()}")
    return 1 if failed_count else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Synchronize ROB RUN item icons into a local cache.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "cache" / "metaforge-rob-run",
        help="Cache location (default: ./cache/metaforge-rob-run).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Revalidate the API catalog and every cached image now (conditional requests are still used).",
    )
    args = parser.parse_args()

    try:
        return sync(args.cache_dir.expanduser(), args.force)
    except SyncError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"Error: local cache I/O failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
