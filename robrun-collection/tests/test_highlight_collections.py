import unittest

import numpy as np

import classifier
from highlight_collections import collection_matches, draw_highlights


class CollectionHighlightTests(unittest.TestCase):
    def test_selects_only_confident_collection_ingredients(self):
        matches = [
            classifier.ItemMatch("vial-with-liquid", "Vial With Liquid", "vial_2", 0, 0, 1, 1, 0.96, False),
            classifier.ItemMatch("vial-with-liquid", "Vial With Liquid", "vial_2", 1, 0, 1, 1, 0.99, True),
            classifier.ItemMatch("not-a-recipe-item", "Other", "other", 2, 0, 1, 1, 0.99, False),
            classifier.ItemMatch("vial-with-liquid", "Vial With Liquid", "vial_2", 3, 0, 1, 1, 0.90, False),
        ]
        selected = collection_matches(matches, {"vial-with-liquid"}, min_confidence=0.93)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].column, 0)

    def test_draw_highlights_only_requested_cell_in_cyan(self):
        image = np.zeros((90, 60, 3), dtype=np.uint8)
        match = classifier.ItemMatch("item", "Item", "item", 2, 3, 1, 1, 0.98, False)
        output = draw_highlights(image, [match], (0, 0, 60, 90), thickness=1)
        self.assertTrue(np.any(np.all(output == (255, 255, 0), axis=2)))
        self.assertFalse(np.any(output[0:25, 0:20]))
        self.assertTrue(np.any(output[31:58, 21:39]))


if __name__ == "__main__":
    unittest.main()
