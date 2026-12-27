"""Tests unitaires de l'audit structurel des annotations YOLO."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml.prefect.vision.annotation_validator import AnnotationValidator
from tests.helpers import create_yolo_dataset


class AnnotationValidatorTests(unittest.TestCase):
    def test_valid_dataset_reports_counts_and_empty_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = create_yolo_dataset(
                Path(tmp),
                {
                    "train": [
                        ("a.jpg", ["0 0.5 0.5 0.2 0.2", "1 0.3 0.3 0.1 0.1"]),
                        ("b.jpg", []),
                    ],
                    "valid": [("c.jpg", ["1 0.5 0.5 0.4 0.4"])],
                    "test": [("d.png", ["0 0.5 0.5 0.2 0.2"])],
                },
            )

            reports = AnnotationValidator(root).validate_dataset()
            by_split = {report.split: report for report in reports}

            self.assertEqual(set(by_split), {"train", "valid", "test"})
            self.assertTrue(all(report.is_valid for report in reports))

            train = by_split["train"]
            self.assertEqual(train.images, 2)
            self.assertEqual(train.labels, 2)
            self.assertEqual(train.annotations, 2)
            self.assertEqual(train.valid_annotations, 2)
            self.assertEqual(train.empty_labels, 1)
            self.assertEqual(train.issues, [])

            self.assertEqual(by_split["valid"].annotations, 1)
            self.assertEqual(by_split["test"].annotations, 1)

    def test_invalid_lines_are_reported_with_specific_codes(self) -> None:
        cases = [
            ("0 0.5 0.5 0.2", "invalid_format"),
            ("2 0.5 0.5 0.2 0.2", "unknown_class"),
            ("0.5 0.5 0.5 0.2 0.2", "invalid_class_id"),
            ("0 nan 0.5 0.2 0.2", "non_finite"),
            ("0 abc 0.5 0.2 0.2", "non_numeric"),
            ("0 0.5 0.5 0.2 0.0", "invalid_dimensions"),
            ("0 0.95 0.5 0.2 0.2", "bbox_out_of_image"),
            ("0 1.2 0.5 0.2 0.2", "coordinate_out_of_range"),
        ]

        for line, expected_code in cases:
            with self.subTest(line=line, expected=expected_code):
                with tempfile.TemporaryDirectory() as tmp:
                    root = create_yolo_dataset(
                        Path(tmp),
                        {
                            "train": [("a.jpg", [line])],
                            "valid": [],
                            "test": [],
                        },
                    )
                    report = AnnotationValidator(root).validate_split("train")
                    self.assertFalse(report.is_valid)
                    self.assertEqual(report.annotations, 1)
                    self.assertEqual(report.valid_annotations, 0)
                    codes = [issue.code for issue in report.issues]
                    self.assertIn(expected_code, codes)
                    self.assertEqual(report.issues[0].file, "a.txt")
                    self.assertEqual(report.issues[0].line, 1)

    def test_missing_label_is_warning_and_orphan_label_is_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_yolo_dataset(root, {"train": [("a.jpg", ["0 0.5 0.5 0.2 0.2"])]})

            label_dir = root / "train" / "labels"
            (label_dir / "a.txt").unlink()
            (label_dir / "orphan.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )

            report = AnnotationValidator(root).validate_split("train")
            self.assertEqual(report.missing_labels, 1)
            self.assertEqual(report.orphan_labels, 1)
            self.assertFalse(report.is_valid)

            codes = {issue.code: issue.severity for issue in report.issues}
            self.assertEqual(codes["missing_label"], "warning")
            self.assertEqual(codes["orphan_label"], "error")


if __name__ == "__main__":
    unittest.main()
