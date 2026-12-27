"""Tests unitaires de la file de revue et du journal de correction."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from ml.prefect.vision.annotation_review import (
    CORRECTION_LOG_COLUMNS,
    REVIEW_QUEUE_COLUMNS,
    AnnotationReviewError,
    build_annotation_review,
    export_review_reports,
    summarize_review,
)
from ml.prefect.vision.split_builder import MANIFEST_COLUMNS
from tests.helpers import create_yolo_dataset, write_csv


def _manifest_row(
    image: str,
    split: str,
    *,
    group_id: str = "",
    crack_count: int = 0,
    dent_count: int = 0,
    physical_group_ids: str = "",
    observation_ids: str = "",
) -> dict[str, object]:
    return {
        "image": image,
        "source_split": split,
        "new_split": split,
        "group_id": group_id or f"group_{Path(image).stem}",
        "physical_group_ids": physical_group_ids,
        "observation_ids": observation_ids,
        "methods": "manual" if physical_group_ids else "singleton",
        "crack_count": crack_count,
        "dent_count": dent_count,
        "image_path": f"{split}/images/{image}",
        "label_path": f"{split}/labels/{Path(image).stem}.txt",
    }


class AnnotationReviewTests(unittest.TestCase):
    def _build_dataset(self, root: Path) -> Path:
        return create_yolo_dataset(
            root,
            {
                "train": [
                    ("empty_train.jpg", []),
                    ("bad_train.jpg", ["0 0.5 0.5"]),
                    ("small_train.jpg", ["0 0.5 0.5 0.02 0.02"]),
                    ("wide_train.jpg", ["1 0.5 0.5 0.8 0.05"]),
                    ("group_a.jpg", ["0 0.5 0.5 0.3 0.3"]),
                    (
                        "group_b.jpg",
                        ["0 0.5 0.5 0.3 0.3", "1 0.15 0.15 0.25 0.25"],
                    ),
                    (
                        "overlap.jpg",
                        [
                            "0 0.5 0.5 0.4 0.4",
                            "0 0.5 0.5 0.4 0.4",
                        ],
                    ),
                ],
                "valid": [
                    ("same_a.jpg", ["0 0.5 0.5 0.3 0.3"]),
                    ("same_b.jpg", ["0 0.5 0.5 0.3 0.3"]),
                ],
                "test": [
                    ("ok_test.jpg", ["1 0.5 0.5 0.3 0.3"]),
                ],
            },
        )

    def _build_manifest(self, root: Path) -> Path:
        rows = [
            _manifest_row("empty_train.jpg", "train"),
            _manifest_row("bad_train.jpg", "train"),
            _manifest_row("small_train.jpg", "train", crack_count=1),
            _manifest_row("wide_train.jpg", "train", dent_count=1),
            _manifest_row(
                "group_a.jpg",
                "train",
                group_id="group_phys",
                physical_group_ids="aircraft_001",
                observation_ids="obs_001",
                crack_count=1,
            ),
            _manifest_row(
                "group_b.jpg",
                "train",
                group_id="group_phys",
                physical_group_ids="aircraft_001",
                observation_ids="obs_001",
                crack_count=1,
                dent_count=1,
            ),
            _manifest_row("overlap.jpg", "train", crack_count=2),
            _manifest_row(
                "same_a.jpg",
                "valid",
                group_id="group_same",
                physical_group_ids="aircraft_002",
                observation_ids="obs_002",
                crack_count=1,
            ),
            _manifest_row(
                "same_b.jpg",
                "valid",
                group_id="group_same",
                physical_group_ids="aircraft_002",
                observation_ids="obs_002",
                crack_count=1,
            ),
            _manifest_row("ok_test.jpg", "test", dent_count=1),
        ]
        return write_csv(root / "split_manifest.csv", MANIFEST_COLUMNS, rows)

    def test_review_builds_sorted_queue_creates_log_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = self._build_dataset(tmp_path / "dataset")
            manifest = self._build_manifest(tmp_path / "metadata")
            corrections = tmp_path / "metadata" / "annotation_corrections.csv"

            result = build_annotation_review(
                dataset,
                manifest_path=manifest,
                corrections_path=corrections,
            )

            self.assertEqual(result.correction_log_action, "created")
            self.assertTrue(corrections.is_file())
            self.assertIn(manifest.name, result.input_sha256)
            self.assertTrue(result.input_sha256[manifest.name])

            with corrections.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.reader(handle)
                self.assertEqual(tuple(next(reader)), CORRECTION_LOG_COLUMNS)
                self.assertEqual(list(reader), [])

            stats = result.stats
            self.assertEqual(stats["images_scanned"], 10)
            self.assertEqual(stats["geometric_anomalies"], 5)
            self.assertEqual(stats["empty_labels"], 1)
            self.assertEqual(stats["total_items"], 8)
            self.assertEqual(
                stats["by_category"],
                {"geometric": 5, "semantic": 2, "structural": 1},
            )
            self.assertEqual(stats["by_priority"], {"high": 3, "medium": 5})
            self.assertEqual(
                stats["by_issue_type"],
                {
                    "empty_label": 1,
                    "extreme_aspect_ratio": 1,
                    "physical_group_annotation_mismatch": 1,
                    "possible_duplicate": 1,
                    "structural_invalid_format": 1,
                    "very_small_area": 1,
                    "very_small_dimension": 2,
                },
            )
            self.assertEqual(
                stats["by_split"],
                {"train": 8},
            )

            entries = result.entries
            self.assertEqual(len(entries), 8)
            priorities = [entry.priority for entry in entries]
            self.assertEqual(priorities[:3], ["high", "high", "high"])
            self.assertEqual(priorities[3:], ["medium"] * 5)

            structural = [
                entry for entry in entries if entry.category == "structural"
            ]
            self.assertEqual(len(structural), 1)
            self.assertEqual(structural[0].image, "bad_train.jpg")
            self.assertEqual(structural[0].split, "train")
            self.assertEqual(structural[0].issue_type, "structural_invalid_format")
            self.assertEqual(structural[0].box_id, "")
            self.assertIn("doit contenir 5 valeurs", structural[0].details)

            geometric = [
                entry for entry in entries if entry.category == "geometric"
            ]
            self.assertEqual(
                sorted(entry.issue_type for entry in geometric),
                [
                    "extreme_aspect_ratio",
                    "possible_duplicate",
                    "very_small_area",
                    "very_small_dimension",
                    "very_small_dimension",
                ],
            )
            small = next(
                entry for entry in geometric if entry.issue_type == "very_small_area"
            )
            self.assertEqual(small.image, "small_train.jpg")
            self.assertEqual(small.box_id, "1")
            self.assertEqual(small.class_name, "crack")
            self.assertEqual(small.priority, "medium")
            self.assertIn("valeur=0.0004", small.details)

            duplicate = next(
                entry
                for entry in geometric
                if entry.issue_type == "possible_duplicate"
            )
            self.assertEqual(duplicate.priority, "high")
            self.assertEqual(duplicate.box_id, "1-2")
            self.assertEqual(duplicate.class_name, "crack")

            semantic = [entry for entry in entries if entry.category == "semantic"]
            empty = next(entry for entry in semantic if entry.issue_type == "empty_label")
            self.assertEqual(empty.image, "empty_train.jpg")
            self.assertEqual(empty.priority, "high")
            mismatch = next(
                entry
                for entry in semantic
                if entry.issue_type == "physical_group_annotation_mismatch"
            )
            self.assertEqual(mismatch.group_id, "group_phys")
            self.assertEqual(mismatch.image, "")
            self.assertEqual(mismatch.priority, "medium")
            self.assertEqual(mismatch.split, "train")
            self.assertIn("2 images", mismatch.details)
            self.assertIn("1c/0d x1", mismatch.details)
            self.assertIn("1c/1d x1", mismatch.details)
            self.assertEqual(
                [entry for entry in semantic if entry.group_id == "group_same"],
                [],
            )

            text = summarize_review(result)
            self.assertIn("Journal correction", text)
            self.assertIn("(created)", text)
            self.assertIn("Éléments en revue: 8", text)

            output_a = tmp_path / "reports_a"
            output_b = tmp_path / "reports_b"
            paths_a = export_review_reports(result, output_a)
            paths_b = export_review_reports(result, output_b)
            self.assertEqual(set(paths_a), {"queue", "summary"})
            for key in paths_a:
                self.assertEqual(
                    paths_a[key].read_bytes(), paths_b[key].read_bytes()
                )

            with paths_a["queue"].open(
                "r", encoding="utf-8-sig", newline=""
            ) as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(
                    tuple(reader.fieldnames or ()), REVIEW_QUEUE_COLUMNS
                )
                rows = list(reader)
            self.assertEqual(len(rows), 8)
            self.assertEqual(rows[0]["review_id"], "review_00001")
            self.assertEqual(rows[-1]["review_id"], "review_00008")
            self.assertTrue(all(row["status"] == "open" for row in rows))
            self.assertTrue(all(row["review_id"] for row in rows))

            payload = json.loads(
                paths_a["summary"].read_text(encoding="utf-8")
            )
            self.assertEqual(payload["schema_version"], "1.0")
            self.assertEqual(payload["stats"]["total_items"], 8)
            self.assertEqual(
                payload["correction_log"]["action"], "created"
            )
            self.assertEqual(
                payload["correction_log"]["columns"],
                list(CORRECTION_LOG_COLUMNS),
            )

    def test_existing_correction_log_is_preserved_and_validated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = self._build_dataset(tmp_path / "dataset")
            manifest = self._build_manifest(tmp_path / "metadata")
            corrections = tmp_path / "metadata" / "annotation_corrections.csv"
            corrections.parent.mkdir(parents=True, exist_ok=True)
            original = (
                "correction_id,image,group_id,split,label_path,issue_codes,"
                "action,old_value,new_value,reason,reviewed_by,reviewed_at,status\n"
                "corr_00001,small_train.jpg,,train,train/labels/small_train.txt,"
                "very_small_area,replace,,,vérifié,human,2026-01-01,done\n"
            ).encode("utf-8-sig")
            corrections.write_bytes(original)

            result = build_annotation_review(
                dataset,
                manifest_path=manifest,
                corrections_path=corrections,
            )
            self.assertEqual(result.correction_log_action, "existing")
            self.assertEqual(corrections.read_bytes(), original)

            bad_log = tmp_path / "bad_log.csv"
            bad_log.write_text("image,action\na.jpg,replace\n", encoding="utf-8")
            with self.assertRaises(AnnotationReviewError):
                build_annotation_review(
                    dataset,
                    manifest_path=manifest,
                    corrections_path=bad_log,
                )

    def test_missing_paths_and_log_not_created_when_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = self._build_dataset(tmp_path / "dataset")
            manifest = self._build_manifest(tmp_path / "metadata")
            corrections = tmp_path / "metadata" / "annotation_corrections.csv"

            # Sans manifeste : seuls les signaux structurels/géométriques/vides.
            result_no_manifest = build_annotation_review(
                dataset,
                corrections_path=corrections,
                ensure_correction_log=False,
            )
            self.assertIsNone(result_no_manifest.manifest_path)
            self.assertEqual(result_no_manifest.correction_log_action, "absent")
            self.assertFalse(corrections.exists())
            self.assertEqual(
                result_no_manifest.stats["by_category"],
                {"geometric": 5, "semantic": 1, "structural": 1},
            )

            with self.assertRaises(FileNotFoundError):
                build_annotation_review(
                    tmp_path / "missing_dataset",
                    corrections_path=corrections,
                )
            with self.assertRaises(FileNotFoundError):
                build_annotation_review(
                    dataset,
                    manifest_path=tmp_path / "missing_manifest.csv",
                    corrections_path=corrections,
                )

    def test_detector_thresholds_are_applied_and_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = self._build_dataset(tmp_path / "dataset")
            corrections = tmp_path / "metadata" / "annotation_corrections.csv"

            baseline = build_annotation_review(
                dataset,
                corrections_path=corrections,
                ensure_correction_log=False,
            )
            baseline_small = sum(
                1
                for entry in baseline.entries
                if entry.issue_type == "very_small_area"
            )
            self.assertEqual(baseline_small, 1)
            self.assertEqual(baseline.parameters["detector_thresholds"], {})

            thresholds = {
                "min_area_ratio": 0.2,
                "min_side_px": 16.0,
                "max_aspect_ratio": 8.0,
                "overlap_threshold": 0.50,
                "duplicate_threshold": 0.85,
            }
            tuned = build_annotation_review(
                dataset,
                corrections_path=corrections,
                ensure_correction_log=False,
                detector_thresholds=thresholds,
            )
            tuned_small = sum(
                1
                for entry in tuned.entries
                if entry.issue_type == "very_small_area"
            )
            self.assertGreater(tuned_small, baseline_small)
            self.assertEqual(tuned.parameters["detector_thresholds"], thresholds)
            for entry in tuned.entries:
                if entry.issue_type == "very_small_area":
                    self.assertIn("seuil=0.2", entry.details)

            with self.assertRaises(ValueError):
                build_annotation_review(
                    dataset,
                    corrections_path=corrections,
                    ensure_correction_log=False,
                    detector_thresholds={"inconnu": 1.0},
                )


if __name__ == "__main__":
    unittest.main()
