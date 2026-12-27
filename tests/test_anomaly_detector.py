"""Tests unitaires de la détection d'anomalies géométriques des annotations."""

from __future__ import annotations

import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from ml.prefect.vision.anomaly_detector import AnnotationAnomalyDetector
from tests.helpers import create_yolo_dataset


class AnomalyDetectorTests(unittest.TestCase):
    def _build_dataset(self, root: Path) -> Path:
        return create_yolo_dataset(
            root,
            {
                "train": [
                    ("normal.jpg", ["0 0.5 0.5 0.5 0.5"]),
                    ("tiny.jpg", ["1 0.5 0.5 0.02 0.02"]),
                    ("strip.jpg", ["0 0.5 0.5 0.5 0.05"]),
                    ("duplicate.jpg", ["0 0.5 0.5 0.5 0.5", "0 0.5 0.5 0.5 0.5"]),
                    ("mixed.jpg", ["0 0.2 0.2 0.4 0.4", "1 0.25 0.2 0.4 0.4"]),
                ],
                "valid": [("ok.jpg", ["1 0.5 0.5 0.5 0.5"])],
                "test": [("ok_test.jpg", ["0 0.5 0.5 0.5 0.5"])],
            },
        )

    def test_detects_each_geometric_anomaly_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._build_dataset(Path(tmp))
            detector = AnnotationAnomalyDetector(root)
            anomalies = detector.analyze_dataset()

            counts = Counter(a.anomaly_type for a in anomalies)
            self.assertEqual(counts["very_small_area"], 1)
            self.assertEqual(counts["very_small_dimension"], 2)
            self.assertEqual(counts["extreme_aspect_ratio"], 1)
            self.assertEqual(counts["possible_duplicate"], 1)
            self.assertEqual(counts["high_overlap"], 1)
            self.assertEqual(len(anomalies), 6)

            images_by_type = Counter(
                (a.anomaly_type, a.image) for a in anomalies
            )
            self.assertEqual(images_by_type[("very_small_area", "tiny")], 1)
            self.assertEqual(images_by_type[("very_small_dimension", "tiny")], 1)
            self.assertEqual(images_by_type[("very_small_dimension", "strip")], 1)
            self.assertEqual(images_by_type[("extreme_aspect_ratio", "strip")], 1)
            self.assertEqual(
                images_by_type[("possible_duplicate", "duplicate")], 1
            )
            self.assertEqual(images_by_type[("high_overlap", "mixed")], 1)
            self.assertNotIn("normal", {a.image for a in anomalies})
            self.assertFalse(any(a.split in {"valid", "test"} for a in anomalies))

    def test_analyze_dataset_is_repeatable_and_export_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._build_dataset(Path(tmp))
            detector = AnnotationAnomalyDetector(root)

            first = detector.analyze_dataset()
            second = detector.analyze_dataset()
            self.assertEqual(len(first), len(second))
            self.assertEqual(
                [a.__dict__ for a in first], [a.__dict__ for a in second]
            )

            output = Path(tmp) / "out" / "anomalies.csv"
            detector.export_csv(output)
            self.assertTrue(output.is_file())

            with output.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
            self.assertEqual(
                reader.fieldnames,
                [
                    "split",
                    "image",
                    "box_id",
                    "class_name",
                    "anomaly_type",
                    "value",
                    "threshold",
                    "severity",
                    "recommendation",
                ],
            )
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(row["severity"] == "review" for row in rows))

    def test_missing_split_directory_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            detector = AnnotationAnomalyDetector(Path(tmp))
            with self.assertRaises(FileNotFoundError):
                detector.analyze_split("train")


if __name__ == "__main__":
    unittest.main()
