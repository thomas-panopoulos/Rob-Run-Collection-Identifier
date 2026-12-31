import tempfile
import unittest
import os
from email.message import Message
from pathlib import Path
from unittest.mock import patch

import sync_images


class ImageSyncTests(unittest.TestCase):
    def test_interrupted_http_response_is_reported_as_sync_error(self):
        import http.client

        class BrokenOpener:
            def open(self, request, timeout):
                raise http.client.IncompleteRead(b"partial", 128)

        with patch.object(sync_images, "opener_for", return_value=BrokenOpener()):
            with self.assertRaisesRegex(sync_images.SyncError, "Network request failed"):
                sync_images.request(
                    "https://static.metaforge.app/rob-run/items/test.webp",
                    sync_images.STATIC_HOST,
                    {},
                    sync_images.MAX_IMAGE_BYTES,
                )

    def test_api_key_file_requires_private_permissions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            key_file = Path(temp_dir) / "api.txt"
            key_file.write_text("test-key-not-real\n", encoding="utf-8")
            key_file.chmod(0o600)
            with patch.object(sync_images, "API_KEY_FILE", key_file), patch.dict(os.environ, {}, clear=True):
                self.assertEqual(sync_images.load_api_key(), "test-key-not-real")

            if os.name != "nt":
                key_file.chmod(0o644)
                with patch.object(sync_images, "API_KEY_FILE", key_file), patch.dict(os.environ, {}, clear=True):
                    with self.assertRaises(sync_images.SyncError):
                        sync_images.load_api_key()

    def test_environment_key_takes_precedence_over_local_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            key_file = Path(temp_dir) / "api.txt"
            key_file.write_text("file-key-not-real\n", encoding="utf-8")
            key_file.chmod(0o600)
            with patch.object(sync_images, "API_KEY_FILE", key_file), patch.dict(
                os.environ, {"METAFORGE_API_KEY": "environment-key-not-real"}, clear=True
            ):
                self.assertEqual(sync_images.load_api_key(), "environment-key-not-real")

    def test_icon_names_are_filtered_and_deduplicated(self):
        catalog = {
            "items": [
                {"slug": "a", "icon": "item_icon_1"},
                {"slug": "b", "icon": "item_icon_1"},
                {"slug": "bad", "icon": "../outside"},
                {"slug": "empty", "icon": None},
            ]
        }
        self.assertEqual(sync_images.icons_from_catalog(catalog), {"item_icon_1": ["a", "b"]})

    def test_webp_container_signature_is_required(self):
        self.assertTrue(sync_images.valid_webp(b"RIFF" + b"\x00\x00\x00\x00" + b"WEBP" + b"payload"))
        self.assertFalse(sync_images.valid_webp(b"<html>not an image</html>"))

    def test_download_writes_only_valid_webp_and_records_hash(self):
        image_bytes = b"RIFF" + b"\x00\x00\x00\x00" + b"WEBP" + b"icon bytes"
        headers = Message()
        headers["ETag"] = '"v1"'
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            with patch.object(sync_images, "request", return_value=(200, image_bytes, headers)):
                changed, record = sync_images.download_icon(cache_dir, "item_icon_1", {}, False)
            image_path = cache_dir / "items" / "item_icon_1.webp"
            self.assertTrue(changed)
            self.assertEqual(image_path.read_bytes(), image_bytes)
            self.assertEqual(record["sha256"], sync_images.sha256(image_bytes))
            self.assertEqual(record["etag"], '"v1"')

    def test_force_uses_conditional_request_and_keeps_file_on_304(self):
        image_bytes = b"RIFF" + b"\x00\x00\x00\x00" + b"WEBP" + b"icon bytes"
        headers = Message()
        headers["ETag"] = '"v1"'
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            image_path = cache_dir / "items" / "item_icon_1.webp"
            image_path.parent.mkdir(parents=True)
            image_path.write_bytes(image_bytes)
            previous = {
                "item_icon_1": {
                    "url": f"{sync_images.STATIC_ROOT}item_icon_1.webp",
                    "checked_at": 0,
                    "etag": '"v1"',
                    "sha256": sync_images.sha256(image_bytes),
                }
            }
            with patch.object(sync_images, "request", return_value=(304, b"", headers)) as mocked:
                changed, record = sync_images.download_icon(cache_dir, "item_icon_1", previous, True)
            self.assertFalse(changed)
            self.assertEqual(image_path.read_bytes(), image_bytes)
            self.assertEqual(record["etag"], '"v1"')
            self.assertEqual(mocked.call_args.args[2]["If-None-Match"], '"v1"')

    def test_invalid_download_does_not_replace_existing_file(self):
        old_bytes = b"RIFF" + b"\x00\x00\x00\x00" + b"WEBP" + b"old"
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            image_path = cache_dir / "items" / "item_icon_1.webp"
            image_path.parent.mkdir(parents=True)
            image_path.write_bytes(old_bytes)
            with patch.object(sync_images, "request", return_value=(200, b"not webp", Message())):
                with self.assertRaises(sync_images.SyncError):
                    sync_images.download_icon(cache_dir, "item_icon_1", {}, True)
            self.assertEqual(image_path.read_bytes(), old_bytes)


if __name__ == "__main__":
    unittest.main()
