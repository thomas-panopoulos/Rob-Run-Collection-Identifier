import os
import tempfile
import threading
import unittest
from pathlib import Path

import app


class AppFolderDiscoveryTests(unittest.TestCase):
    def _make_state(self, folder=None):
        state = app.AppState.__new__(app.AppState)
        state.lock = threading.Lock()
        state.folder = folder
        state.seen_files = {}
        state.status = ""
        return state

    def test_automatically_discovered_folder_skips_old_screenshots(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            screenshots = []
            for name, timestamp in (
                ("oldest.png", 1_700_000_000_000_000_000),
                ("middle.png", 1_700_000_001_000_000_000),
                ("latest.png", 1_700_000_002_000_000_000),
            ):
                path = folder / name
                path.write_bytes(b"image")
                os.utime(path, ns=(timestamp, timestamp))
                screenshots.append(path)

            state = self._make_state()
            selected = state._adopt_discovered_folder(folder)

            self.assertEqual(selected, folder)
            self.assertEqual(state.folder, folder)
            self.assertEqual(set(state.seen_files), set(screenshots[:2]))
            self.assertNotIn(screenshots[2], state.seen_files)
            self.assertEqual(state.status, f"Watching {folder}")

    def test_auto_discovery_does_not_override_a_manual_folder(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manual_folder = Path(temp_dir) / "manual"
            auto_folder = Path(temp_dir) / "auto"
            manual_folder.mkdir()
            auto_folder.mkdir()

            state = self._make_state(manual_folder)
            selected = state._adopt_discovered_folder(auto_folder)

            self.assertEqual(selected, manual_folder)
            self.assertEqual(state.folder, manual_folder)
            self.assertEqual(state.seen_files, {})


if __name__ == "__main__":
    unittest.main()
