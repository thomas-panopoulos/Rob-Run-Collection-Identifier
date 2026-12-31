import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import numpy as np

import classifier
import sync_images
from rob_run.types import ClassificationError, ImageRect, ItemMatch, SyncError


class SharedTypesTests(unittest.TestCase):
    def test_classifier_uses_shared_model_and_error_types(self):
        self.assertIs(classifier.ItemMatch, ItemMatch)
        self.assertIs(classifier.ClassificationError, ClassificationError)

    def test_sync_module_uses_shared_error_type(self):
        self.assertIs(sync_images.SyncError, SyncError)

    def test_shared_image_rectangle_alias(self):
        box: ImageRect = (0, 0, 372, 558)
        self.assertEqual(box, (0, 0, 372, 558))


class ParallelInferenceTests(unittest.TestCase):
    def test_worker_count_respects_cpu_count_and_environment_limit(self):
        with patch.dict(os.environ, {"ROB_RUN_WORKERS": "3"}):
            with patch.object(os, "process_cpu_count", return_value=8, create=True):
                self.assertEqual(classifier._inference_worker_count(12), 3)

    def test_worker_count_never_exceeds_available_tasks(self):
        with patch.dict(os.environ, {"ROB_RUN_WORKERS": "16"}):
            with patch.object(os, "process_cpu_count", return_value=8, create=True):
                self.assertEqual(classifier._inference_worker_count(2), 2)
                self.assertEqual(classifier._inference_worker_count(1), 1)

    def test_inventory_inference_dispatches_templates_to_shared_thread_pool(self):
        image = np.zeros((558, 372, 3), dtype=np.uint8)
        pool = MagicMock()
        pool.map.return_value = [[], [], [], []]

        with (
            patch.object(classifier, "_get_feature_banks", return_value=[object()] * 4),
            patch.object(classifier, "_match_item_candidates", return_value=[]),
            patch.object(classifier, "_INFERENCE_EXECUTOR", pool),
        ):
            results = classifier.classify_inventory(
                image,
                (0, 0, 372, 558),
                {},
            )

        self.assertEqual(results, [])
        pool.map.assert_called_once()

    def test_shared_executor_runs_template_matches_concurrently(self):
        image = np.zeros((558, 372, 3), dtype=np.uint8)
        barrier = threading.Barrier(4)

        def wait_for_other_workers(*_args):
            barrier.wait(timeout=5)
            return []

        with ThreadPoolExecutor(max_workers=4) as executor:
            with (
                patch.object(classifier, "_get_feature_banks", return_value=[object()] * 4),
                patch.object(classifier, "_match_item_candidates", side_effect=wait_for_other_workers),
                patch.object(classifier, "_INFERENCE_EXECUTOR", executor),
            ):
                results = classifier.classify_inventory(
                    image,
                    (0, 0, 372, 558),
                    {},
                )

        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
