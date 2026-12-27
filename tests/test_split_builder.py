"""Tests unitaires du manifeste de split déterministe et sans fuite."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ml.prefect.vision.grouping import (
    PHYSICAL_REQUIRED_COLUMNS,
    build_grouping,
)
from ml.prefect.vision.split_builder import (
    MANIFEST_COLUMNS,
    SPLIT_NAMES,
    SplitError,
    SplitLeakError,
    SplitParameters,
    assert_manifest_valid,
    build_split_manifest,
    export_split_manifest,
    read_manifest,
    serialize_manifest,
    validate_manifest,
)
from tests.helpers import create_yolo_dataset, write_csv

PHYSICAL_COLUMNS = [
    *PHYSICAL_REQUIRED_COLUMNS,
    "notes",
    "method",
    "score",
    "threshold",
]


def _manual_row(
    image: str,
    physical_group_id: str = "aircraft_001",
    observation_id: str = "damage_observation_001",
) -> dict[str, str]:
    return {
        "image": image,
        "physical_group_id": physical_group_id,
        "observation_id": observation_id,
        "relation": "same_damage_different_view",
        "source": "manual",
        "confidence": "high",
        "reviewed_by": "human",
        "notes": "même dommage physique",
        "method": "",
        "score": "",
        "threshold": "",
    }


def _twenty_balanced_groups(root: Path) -> Path:
    entries = [
        (
            f"sample_{index:02d}.jpg",
            ["0 0.5 0.5 0.2 0.2", "0 0.3 0.3 0.1 0.1", "1 0.6 0.6 0.2 0.2"],
        )
        for index in range(20)
    ]
    return create_yolo_dataset(
        root,
        {"train": entries, "valid": [], "test": []},
    )


class SplitBuilderTests(unittest.TestCase):
    def test_build_is_balanced_deterministic_and_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = _twenty_balanced_groups(tmp_path / "dataset")
            grouping = build_grouping(dataset)
            self.assertEqual(grouping.stats["groups"], 20)

            parameters = SplitParameters(seed=42, restarts=8, max_iterations=500)
            first = build_split_manifest(grouping, parameters)
            second = build_split_manifest(grouping, parameters)

            self.assertEqual(first.score, 0.0)
            self.assertEqual(first.validation.errors, [])
            self.assertEqual(first.validation.groups, 20)
            for split in SPLIT_NAMES:
                self.assertEqual(first.stats["per_split"][split]["images"], {
                    "train": 14,
                    "valid": 3,
                    "test": 3,
                }[split])
                self.assertEqual(first.stats["per_split"][split]["cracks"], {
                    "train": 28,
                    "valid": 6,
                    "test": 6,
                }[split])
                self.assertEqual(first.stats["per_split"][split]["dents"], {
                    "train": 14,
                    "valid": 3,
                    "test": 3,
                }[split])

            self.assertEqual(len(first.rows), 20)
            self.assertEqual(serialize_manifest(first.rows), serialize_manifest(second.rows))
            self.assertEqual(first.rows, second.rows)
            self.assertEqual(first.assignment, second.assignment)

            # Chaque groupe est intégralement dans un seul split.
            group_splits: dict[str, set[str]] = {}
            for row in first.rows:
                group_splits.setdefault(str(row["group_id"]), set()).add(
                    str(row["new_split"])
                )
            self.assertEqual(len(group_splits), 20)
            self.assertTrue(all(len(splits) == 1 for splits in group_splits.values()))
            self.assertEqual(
                {row["image"] for row in first.rows},
                set(grouping.images),
            )

            # Export, hash et relecture.
            output_dir = tmp_path / "exports" / "first"
            manifest_path = output_dir / "split_manifest.csv"
            summary_path = output_dir / "summary.json"
            summary_a = export_split_manifest(first, manifest_path, summary_path)
            payload = manifest_path.read_bytes()
            self.assertEqual(
                summary_a["manifest_sha256"],
                hashlib.sha256(payload).hexdigest(),
            )
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, summary_a)
            self.assertEqual(loaded["schema_version"], "1.0")
            self.assertEqual(loaded["split_parameters"]["seed"], 42)
            self.assertEqual(
                loaded["split_parameters"]["ratios"],
                {"train": 0.7, "valid": 0.15, "test": 0.15},
            )
            self.assertEqual(loaded["stats"]["totals"]["images"], 20)
            self.assertEqual(loaded["stats"]["totals"]["groups"], 20)
            self.assertTrue(loaded["validation"]["is_valid"])
            self.assertIn("dataset", loaded["grouping_parameters"])
            self.assertIn("input_sha256", json.dumps(loaded))

            with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames or ()), MANIFEST_COLUMNS)
                raw_rows = list(reader)
            self.assertEqual(len(raw_rows), 20)

            manifest_rows = read_manifest(manifest_path)
            self.assertEqual(len(manifest_rows), 20)
            reread_report = validate_manifest(
                manifest_rows, known_images=grouping.images.keys()
            )
            self.assertTrue(reread_report.is_valid)
            self.assertEqual(reread_report.errors, [])
            assert_manifest_valid(reread_report)

            # Deuxième export identique octet pour octet.
            manifest_b = tmp_path / "exports" / "second" / "split_manifest.csv"
            summary_b = tmp_path / "exports" / "second" / "summary.json"
            export_split_manifest(second, manifest_b, summary_b)
            self.assertEqual(manifest_path.read_bytes(), manifest_b.read_bytes())
            self.assertEqual(summary_path.read_bytes(), summary_b.read_bytes())

    def test_physical_group_crossing_source_splits_stays_in_one_new_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = create_yolo_dataset(
                tmp_path / "dataset",
                {
                    "train": [
                        ("view_0bos.jpg", ["0 0.5 0.5 0.2 0.2"]),
                        ("single_a.jpg", ["1 0.5 0.5 0.2 0.2"]),
                        ("single_b.jpg", ["0 0.5 0.5 0.2 0.2"]),
                    ],
                    "valid": [
                        ("view_IN7.jpg", ["0 0.5 0.5 0.2 0.2"]),
                        ("single_c.jpg", []),
                    ],
                    "test": [
                        ("view_kbe3.jpg", ["1 0.5 0.5 0.2 0.2"]),
                        ("single_d.jpg", ["0 0.5 0.5 0.2 0.2"]),
                    ],
                },
            )
            physical = write_csv(
                tmp_path / "physical.csv",
                PHYSICAL_COLUMNS,
                [
                    _manual_row("view_0bos.jpg"),
                    _manual_row("view_IN7.jpg"),
                    _manual_row("view_kbe3.jpg"),
                ],
            )
            grouping = build_grouping(
                dataset,
                physical_groups_csv=physical,
                use_filename_heuristic=False,
            )
            self.assertEqual(grouping.error_conflicts, [])
            self.assertEqual(grouping.stats["groups"], 5)
            self.assertEqual(grouping.stats["source_groups_crossing_splits"], 1)

            build = build_split_manifest(
                grouping,
                SplitParameters(seed=3, restarts=4, max_iterations=100),
            )
            self.assertTrue(build.validation.is_valid)

            rows_by_image = {str(row["image"]): row for row in build.rows}
            splits = {
                rows_by_image[name]["new_split"]
                for name in ("view_0bos.jpg", "view_IN7.jpg", "view_kbe3.jpg")
            }
            self.assertEqual(len(splits), 1)
            for name in ("view_0bos.jpg", "view_IN7.jpg", "view_kbe3.jpg"):
                row = rows_by_image[name]
                self.assertEqual(row["physical_group_ids"], "aircraft_001")
                self.assertEqual(row["observation_ids"], "damage_observation_001")
                self.assertIn("physical_group", str(row["methods"]))
                self.assertEqual(
                    row["image_path"], f"{row['source_split']}/images/{name}"
                )
                self.assertEqual(
                    row["label_path"],
                    f"{row['source_split']}/labels/{Path(name).stem}.txt",
                )

            # Toute répartition manuelle du groupe sur deux splits est refusée.
            tampered = [dict(row) for row in build.rows]
            target = next(
                row
                for row in tampered
                if row["image"] == "view_0bos.jpg"
            )
            other_split = next(
                split for split in SPLIT_NAMES if split != target["new_split"]
            )
            target["new_split"] = other_split
            report = validate_manifest(tampered)
            self.assertFalse(report.is_valid)
            self.assertTrue(
                any("réparti sur plusieurs splits" in error for error in report.errors)
            )
            with self.assertRaises(SplitLeakError):
                assert_manifest_valid(report)

    def test_validate_manifest_detects_duplicates_and_physical_leaks(self) -> None:
        rows = [
            {
                "image": "a.jpg",
                "new_split": "train",
                "group_id": "g1",
                "physical_group_ids": "pg1",
                "observation_ids": "obs1",
            },
            {
                "image": "b.jpg",
                "new_split": "test",
                "group_id": "g1",
                "physical_group_ids": "pg1",
                "observation_ids": "obs1",
            },
            {
                "image": "a.jpg",
                "new_split": "valid",
                "group_id": "g2",
                "physical_group_ids": "pg2",
                "observation_ids": "obs1",
            },
            {
                "image": "c.jpg",
                "new_split": "test",
                "group_id": "g3",
                "physical_group_ids": "pg2",
                "observation_ids": "obs2",
            },
            {
                "image": "d.jpg",
                "new_split": "invalid",
                "group_id": "g4",
                "physical_group_ids": "",
                "observation_ids": "",
            },
            {
                "image": "",
                "new_split": "train",
                "group_id": "g5",
                "physical_group_ids": "",
                "observation_ids": "",
            },
            {
                "image": "e.jpg",
                "new_split": "train",
                "group_id": "",
                "physical_group_ids": "",
                "observation_ids": "",
            },
        ]

        report = validate_manifest(rows)
        self.assertFalse(report.is_valid)
        joined = "\n".join(report.errors)
        self.assertIn("Groupe g1 réparti sur plusieurs splits", joined)
        self.assertIn("physical_group_id pg1 réparti sur plusieurs splits", joined)
        self.assertIn("observation_id obs1 réparti sur plusieurs splits", joined)
        self.assertIn("Image dupliquée", joined)
        self.assertIn("split invalide", joined)
        self.assertIn("image vide", joined)
        self.assertIn("group_id vide", joined)

        # Images manquantes / inconnues par rapport à l'inventaire.
        known_report = validate_manifest(
            [
                {
                    "image": "a.jpg",
                    "new_split": "train",
                    "group_id": "g1",
                },
                {
                    "image": "unknown.jpg",
                    "new_split": "train",
                    "group_id": "g2",
                },
            ],
            known_images=["a.jpg", "missing.jpg"],
        )
        self.assertTrue(
            any("Image absente du manifeste : missing.jpg" in e for e in known_report.errors)
        )
        self.assertTrue(
            any(
                "Image inconnue du dataset dans le manifeste : unknown.jpg" in e
                for e in known_report.errors
            )
        )

        empty_report = validate_manifest([])
        self.assertFalse(empty_report.is_valid)
        self.assertEqual(empty_report.errors, ["Manifeste vide."])

        partial_report = validate_manifest(
            [{"image": "a.jpg", "new_split": "train", "group_id": "g1"}]
        )
        self.assertTrue(partial_report.is_valid)
        self.assertEqual(len(partial_report.warnings), 2)
        self.assertTrue(any("valid" in w for w in partial_report.warnings))
        self.assertTrue(any("test" in w for w in partial_report.warnings))

    def test_parameters_validation_and_minimum_groups(self) -> None:
        valid = SplitParameters().normalized()
        self.assertEqual(valid.seed, 42)
        self.assertEqual(
            valid.ratios, {"train": 0.7, "valid": 0.15, "test": 0.15}
        )

        invalid_cases = [
            SplitParameters(ratios={"train": 0.7, "valid": 0.2}),
            SplitParameters(ratios={"train": 0.6, "valid": 0.2, "test": 0.1}),
            SplitParameters(ratios={"train": 0.8, "valid": -0.1, "test": 0.3}),
            SplitParameters(restarts=0),
            SplitParameters(max_iterations=-1),
        ]
        for parameters in invalid_cases:
            with self.subTest(parameters=parameters):
                with self.assertRaises(ValueError):
                    parameters.normalized()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = create_yolo_dataset(
                tmp_path / "dataset",
                {
                    "train": [("a.jpg", []), ("b.jpg", [])],
                    "valid": [],
                    "test": [],
                },
            )
            grouping = build_grouping(dataset)
            with self.assertRaises(SplitError):
                build_split_manifest(grouping)

    def test_read_manifest_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                read_manifest(tmp_path / "missing.csv")

            bad = tmp_path / "bad.csv"
            bad.write_text("image,new_split\nx.jpg,train\n", encoding="utf-8")
            with self.assertRaises(ValueError) as context:
                read_manifest(bad)
            self.assertIn("group_id", str(context.exception))


if __name__ == "__main__":
    unittest.main()
