import argparse
import unittest

import cv2
import numpy as np

import classifier


class InventoryClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        color = np.zeros((18, 38, 3), dtype=np.uint8)
        cv2.rectangle(color, (3, 5), (34, 12), (40, 170, 230), thickness=-1)
        cv2.circle(color, (10, 8), 3, (220, 220, 30), thickness=-1)
        cv2.line(color, (5, 14), (33, 3), (230, 60, 120), thickness=2)
        mask = np.full(color.shape[:2], 255, dtype=np.uint8)
        cls.target = classifier.Template(
            slug="synthetic-item",
            name="Synthetic Item",
            icon="synthetic_item",
            width_cells=2,
            height_cells=1,
            color=color,
            mask=mask,
        )
        cls.templates = {(2, 1): [cls.target]}

    def test_detects_pasted_template_in_6_by_9_grid(self):
        cell = 48
        image = np.full((9 * cell, 6 * cell, 3), 28, dtype=np.uint8)
        template = self.target
        fill = 0.84
        scale = min(
            (template.width_cells * cell * 0.94 * fill) / template.color.shape[1],
            (template.height_cells * cell * 0.94 * fill) / template.color.shape[0],
        )
        width = max(1, round(template.color.shape[1] * scale))
        height = max(1, round(template.color.shape[0] * scale))
        color = cv2.resize(template.color, (width, height), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(template.mask, (width, height), interpolation=cv2.INTER_NEAREST) > 0
        column, row = 2, 3
        left = column * cell + (template.width_cells * cell - width) // 2
        top = row * cell + (template.height_cells * cell - height) // 2
        image[top : top + height, left : left + width][mask] = color[mask]

        results = classifier.classify_inventory(
            image,
            (0, 0, image.shape[1], image.shape[0]),
            self.templates,
            min_confidence=0.6,
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].icon, "synthetic_item")
        self.assertEqual((results[0].column, results[0].row), (column, row))

    def test_rejects_non_square_cell_geometry(self):
        image = np.zeros((300, 300, 3), dtype=np.uint8)
        with self.assertRaises(classifier.ClassificationError):
            classifier.classify_inventory(image, (0, 0, 300, 300), self.templates)

    def test_parses_catalog_cell_sizes(self):
        self.assertEqual(classifier.parse_item_size("4 × 2"), (4, 2))
        self.assertEqual(classifier.parse_item_size("2 x 1"), (2, 1))
        self.assertIsNone(classifier.parse_item_size(None))
        self.assertIsNone(classifier.parse_item_size("unknown"))

    def test_parses_cli_box_and_rejects_invalid_values(self):
        self.assertEqual(classifier.parse_box(" 12, 24, 608, 903 "), (12, 24, 608, 903))
        for value in ("1,2,3", "x,2,3,4", "1,2,0,4"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                classifier.parse_box(value)

    def test_feature_bank_is_reused_for_same_template_collection(self):
        first = classifier._get_feature_banks(self.templates)
        second = classifier._get_feature_banks(self.templates)
        self.assertIs(first, second)

    def test_ambiguity_requires_a_similarly_scored_different_item(self):
        other = classifier.Template(
            slug="different-item",
            name="Different Item",
            icon="different_item",
            width_cells=2,
            height_cells=1,
            color=self.target.color,
            mask=self.target.mask,
        )
        rect = (10, 20, 50, 40)

        self.assertTrue(
            classifier._is_ambiguous_candidate(
                0.99, self.target, rect, [(0.98, other, rect)], 0.025
            )
        )
        self.assertFalse(
            classifier._is_ambiguous_candidate(
                0.50, self.target, rect, [(0.99, other, rect)], 0.025
            )
        )
        self.assertFalse(
            classifier._is_ambiguous_candidate(
                0.99, self.target, rect, [(0.98, self.target, rect)], 0.025
            )
        )


if __name__ == "__main__":
    unittest.main()
