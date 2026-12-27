"""Tests unitaires de l'audit du manifeste et des distributions par split."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from ml.prefect.vision.dataset_audit import (
    DISTRIBUTION_COLUMNS,
    audit_dataset,
    export_audit_reports,
    summarize_audit,
)
from ml.prefect.vision.grouping import PHYSICAL_REQUIRED_COLUMNS, build_grouping
from ml.prefect.vision.split_builder import (
    MANIFEST_COLUMNS,
    SplitParameters,
    build_split_manifest,
    export_split_manifest,
)
from tests.helpers import create_yolo_dataset, write_csv

PHYSICAL_COLUMNS = [
    *PHYSICAL_REQUIRED_COLUMNS,
    "notes",
    "method",
    "score",
    "threshold",
]


def _physical_row(image: str) -> dict[str, str]:
    return {
        "image": image,
        "physical_group_id": "aircraft_001",
        "observation_id": "damage_observation_001",
        "relation": "same_damage_different_view",
        "source": "manual",
        "confidence": "high",
        "reviewed_by": "human",
        "notes": "même dommage",
        "method": "",
        "score": "",
        "threshold": "",
    }


class DatasetAuditTests(unittest.TestCase):
    def _build_dataset(self, root: Path) -> Path:
        return create_yolo_dataset(
            root,
            {
                "train": [
                    (
                        "g_a1.jpg",
                        ["0 0.5 0.5 0.4 0.4", "1 0.5 0.5 0.2 0.2"],
                    ),
                    ("g_a2.jpg", ["1 0.5 0.5 0.02 0.02"]),
                ],
                "valid": [
                    ("g_b1.jpg", ["0 0.5 0.5 0.3 0.3"]),
                    ("solo_v.jpg", []),
                ],
                "test": [
                    ("g_b2.jpg", ["0 0.5 0.5 0.3 0.3"]),
                    ("solo_t.jpg", ["1 0.5 0.5 0.5 0.05"]),
                ],
            },
        )

    def _build_manifest_bundle(self, tmp_path: Path) -> tuple[Path, Path, Path]:
        dataset = self._build_dataset(tmp_path / "dataset")
        physical = write_csv(
            tmp_path / "physical.csv",
            PHYSICAL_COLUMNS,
            [
                _physical_row("g_a1.jpg"),
                _physical_row("g_a2.jpg"),
                _physical_row("g_b1.jpg"),
            ],
        )
        grouping = build_grouping(
            dataset,
            physical_groups_csv=physical,
            use_filename_heuristic=False,
        )
        build = build_split_manifest(
            grouping,
            SplitParameters(seed=11, restarts=4, max_iterations=100),
        )
        manifest = tmp_path / "metadata" / "split_manifest.csv"
        summary = tmp_path / "metadata" / "split_manifest_summary.json"
        export_split_manifest(build, manifest, summary)
        return dataset, manifest, summary

    def test_audit_valid_manifest_distributions_and_transitions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset, manifest, summary = self._build_manifest_bundle(tmp_path)

            # Le résumé voisin du manifeste est détecté automatiquement.
            result = audit_dataset(dataset, manifest)

            self.assertTrue(result.is_valid)
            self.assertEqual(result.validation.errors, [])
            self.assertEqual(result.integrity_errors, [])
            self.assertTrue(result.summary_check["checked"])
            self.assertTrue(result.summary_check["is_consistent"])
            self.assertEqual(result.summary_path, summary.resolve())

            totals = result.stats["totals"]
            self.assertEqual(totals["images"], 6)
            self.assertEqual(totals["manifest_images"], 6)
            self.assertEqual(totals["groups"], 4)
            self.assertEqual(totals["physical_groups"], 1)
            self.assertEqual(totals["observations"], 1)
            self.assertEqual(totals["cracks"], 3)
            self.assertEqual(totals["dents"], 3)
            self.assertEqual(totals["annotations"], 6)
            self.assertEqual(totals["boxes_analyzed"], 6)
            self.assertEqual(totals["empty_labels"], 1)

            candidate = result.stats["candidate_splits"]
            self.assertEqual(
                sum(values["images"] for values in candidate.values()), 6
            )
            self.assertEqual(
                sum(values["groups"] for values in candidate.values()), 4
            )
            self.assertEqual(
                sum(values["cracks"] for values in candidate.values()), 3
            )
            self.assertEqual(
                sum(values["dents"] for values in candidate.values()), 3
            )
            self.assertEqual(
                sum(values["annotations"] for values in candidate.values()), 6
            )
            self.assertEqual(
                sum(values["empty_labels"] for values in candidate.values()), 1
            )
            for keys in (
                ("image_share",),
                ("group_share",),
                ("annotation_share",),
            ):
                total_share = sum(
                    values[keys[0]] for values in candidate.values()
                )
                self.assertAlmostEqual(total_share, 1.0, places=5)

            self.assertEqual(
                sum(values["small_area_boxes"] for values in candidate.values()),
                1,
            )
            self.assertEqual(
                sum(
                    values["small_dimension_boxes"]
                    for values in candidate.values()
                ),
                3,
            )
            self.assertEqual(
                sum(
                    values["extreme_aspect_boxes"]
                    for values in candidate.values()
                ),
                1,
            )

            source = result.stats["source_splits"]
            self.assertEqual(
                {split: source[split]["images"] for split in ("train", "valid", "test")},
                {"train": 2, "valid": 2, "test": 2},
            )

            transitions = result.stats["transitions"]
            matrix = transitions["source_to_new_images"]
            self.assertEqual(sum(sum(row.values()) for row in matrix.values()), 6)
            group_audit = transitions["group_audit"]
            self.assertEqual(group_audit["groups_total"], 4)
            self.assertEqual(
                group_audit["groups_merged_from_multiple_source_splits"], 1
            )
            self.assertEqual(
                group_audit["images_stayed_source_split"]
                + group_audit["images_moved"],
                6,
            )

            physical_group = next(
                group
                for group in result.group_transitions
                if group["physical_group_ids"]
            )
            self.assertEqual(physical_group["source_splits"], ["train", "valid"])
            self.assertEqual(physical_group["images"], 3)
            self.assertFalse(physical_group["stayed"])
            self.assertEqual(physical_group["physical_group_ids"], ["aircraft_001"])

            summary_text = summarize_audit(result)
            self.assertIn("Statut   : OK", summary_text)
            self.assertIn("Transitions source -> candidat", summary_text)
            self.assertIn("Resume JSON : coherent", summary_text)

            # Exports déterministes.
            reports_a = export_audit_reports(result, tmp_path / "audit_a")
            reports_b = export_audit_reports(result, tmp_path / "audit_b")
            self.assertEqual(
                set(reports_a), {"report", "distributions", "transitions"}
            )
            for key in reports_a:
                self.assertEqual(
                    reports_a[key].read_bytes(), reports_b[key].read_bytes()
                )

            report_payload = json.loads(
                reports_a["report"].read_text(encoding="utf-8")
            )
            self.assertTrue(report_payload["is_valid"])
            self.assertEqual(report_payload["errors"], [])
            self.assertEqual(report_payload["stats"]["totals"]["images"], 6)

            with reports_a["distributions"].open(
                "r", encoding="utf-8-sig", newline=""
            ) as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames or ()), DISTRIBUTION_COLUMNS)
                rows = list(reader)
            self.assertEqual(len(rows), 6)
            self.assertEqual(
                {row["scheme"] for row in rows}, {"source", "candidate"}
            )

            with reports_a["transitions"].open(
                "r", encoding="utf-8-sig", newline=""
            ) as handle:
                transition_rows = list(csv.DictReader(handle))
            self.assertEqual(len(transition_rows), 4)
            leaked_row = next(
                row for row in transition_rows if row["physical_group_ids"]
            )
            self.assertEqual(leaked_row["source_splits"], "train;valid")
            self.assertEqual(leaked_row["stayed"], "false")

    def test_audit_detects_manifest_path_and_summary_inconsistencies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = create_yolo_dataset(
                tmp_path / "dataset",
                {
                    "train": [("a.jpg", ["0 0.5 0.5 0.2 0.2"]), ("b.jpg", []), ("c.jpg", [])],
                    "valid": [],
                    "test": [],
                },
            )
            manifest = tmp_path / "bad_manifest.csv"
            fields = [
                *MANIFEST_COLUMNS,
            ]
            rows = [
                {
                    "image": "a.jpg",
                    "source_split": "valid",
                    "new_split": "train",
                    "group_id": "g1",
                    "physical_group_ids": "pg1",
                    "observation_ids": "obs1",
                    "methods": "manual",
                    "crack_count": 1,
                    "dent_count": 0,
                    "image_path": "train/images/WRONG.jpg",
                    "label_path": "train/labels/missing.txt",
                },
                {
                    "image": "b.jpg",
                    "source_split": "train",
                    "new_split": "test",
                    "group_id": "g1",
                    "physical_group_ids": "pg1",
                    "observation_ids": "obs1",
                    "methods": "manual",
                    "crack_count": 0,
                    "dent_count": 0,
                    "image_path": "train/images/b.jpg",
                    "label_path": "train/labels/b.txt",
                },
                {
                    "image": "unknown.jpg",
                    "source_split": "train",
                    "new_split": "train",
                    "group_id": "g2",
                    "physical_group_ids": "",
                    "observation_ids": "",
                    "methods": "singleton",
                    "crack_count": 0,
                    "dent_count": 0,
                    "image_path": "train/images/unknown.jpg",
                    "label_path": "train/labels/unknown.txt",
                },
            ]
            write_csv(manifest, fields, rows)

            summary = tmp_path / "summary.json"
            summary.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "manifest_sha256": "not-the-good-hash",
                        "stats": {
                            "totals": {"images": 99, "groups": 2},
                            "per_split": {
                                split: {
                                    "images": 0,
                                    "groups": 0,
                                    "cracks": 0,
                                    "dents": 0,
                                }
                                for split in ("train", "valid", "test")
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            result = audit_dataset(dataset, manifest, summary_path=summary)
            self.assertFalse(result.is_valid)
            self.assertFalse(result.summary_check["is_consistent"])

            validation_text = "\n".join(result.validation.errors)
            self.assertIn("Image absente du manifeste : c.jpg", validation_text)
            self.assertIn("Image inconnue du dataset dans le manifeste : unknown.jpg", validation_text)
            self.assertIn("Groupe g1 réparti sur plusieurs splits", validation_text)
            self.assertIn("physical_group_id pg1 réparti sur plusieurs splits", validation_text)
            self.assertIn("observation_id obs1 réparti sur plusieurs splits", validation_text)

            integrity_text = "\n".join(result.integrity_errors)
            self.assertIn("source_split='valid'", integrity_text)
            self.assertIn("image_path='train/images/WRONG.jpg'", integrity_text)
            self.assertIn("image_path introuvable sur disque", integrity_text)
            self.assertIn("label_path='train/labels/missing.txt'", integrity_text)
            self.assertIn("label_path introuvable sur disque", integrity_text)
            self.assertIn("Image du dataset absente du manifeste : c.jpg", integrity_text)
            self.assertIn("SHA-256 du resume different du manifeste", integrity_text)
            self.assertIn("Resume incoherent : total images 99 != 3", integrity_text)

            # Les compteurs ne prennent que les lignes valides (a.jpg, b.jpg).
            self.assertEqual(result.stats["totals"]["images"], 3)
            self.assertEqual(result.stats["totals"]["manifest_images"], 2)
            self.assertEqual(result.stats["totals"]["groups"], 1)

            summary_text = summarize_audit(result)
            self.assertIn("Statut   : ECHEC", summary_text)
            self.assertIn("Resume JSON : INCOHERENT", summary_text)

            with self.assertRaises(FileNotFoundError):
                audit_dataset(dataset, tmp_path / "missing.csv")
            with self.assertRaises(FileNotFoundError):
                audit_dataset(
                    dataset, manifest, summary_path=tmp_path / "missing.json"
                )
            with self.assertRaises(ValueError):
                audit_dataset(
                    dataset,
                    manifest,
                    target_ratios={"train": 0.8, "valid": 0.2, "test": 0.0},
                )


if __name__ == "__main__":
    unittest.main()
