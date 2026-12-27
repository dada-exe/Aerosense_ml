"""Tests unitaires du regroupement physique et quasi-doublons vision."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml.prefect.vision.grouping import (
    PHYSICAL_REQUIRED_COLUMNS,
    build_grouping,
    export_grouping_reports,
)
from ml.prefect.vision.split_builder import (
    GroupingMetadataError,
    SplitError,
    build_split_manifest,
)
from tests.helpers import create_yolo_dataset, write_csv

PHYSICAL_COLUMNS = [
    *PHYSICAL_REQUIRED_COLUMNS,
    "notes",
    "method",
    "score",
    "threshold",
]
DECISION_COLUMNS = [
    "decision_id",
    "image_a",
    "image_b",
    "decision",
    "relation",
    "source",
    "confidence",
    "reviewed_by",
    "notes",
]
NEAR_DUPLICATE_COLUMNS = ["image_a", "image_b", "distance"]


def _manual_row(
    image: str,
    physical_group_id: str = "aircraft_001",
    observation_id: str = "damage_observation_001",
    **overrides: str,
) -> dict[str, str]:
    row = {
        "image": image,
        "physical_group_id": physical_group_id,
        "observation_id": observation_id,
        "relation": "same_damage_different_view",
        "source": "manual",
        "confidence": "high",
        "reviewed_by": "human",
        "notes": "same physical damage",
        "method": "",
        "score": "",
        "threshold": "",
    }
    row.update(overrides)
    return row


def _automated_row(
    image: str,
    method: str = "sift",
    score: str = "0.9487",
    threshold: str = "0.75",
    **overrides: str,
) -> dict[str, str]:
    row = _manual_row(
        image,
        relation="near_duplicate",
        source="visual_registration",
        reviewed_by="automated",
        method=method,
        score=score,
        threshold=threshold,
    )
    row.update(overrides)
    return row


class GroupingTests(unittest.TestCase):
    def _build_dataset(self, root: Path) -> Path:
        return create_yolo_dataset(
            root,
            {
                "train": [
                    ("73_10_JPG_jpg.rf.aaa.jpg", ["0 0.5 0.5 0.2 0.2"]),
                    ("73_11_JPG_jpg.rf.bbb.jpg", ["1 0.5 0.5 0.2 0.2"]),
                    ("IMG_2911-6g3_jpg.rf.0bos.jpg", ["0 0.5 0.5 0.2 0.2"]),
                    ("IMG_2911-6g3_jpg.rf.IN7.jpg", ["0 0.5 0.5 0.2 0.2"]),
                    ("lonely.jpg", []),
                ],
                "valid": [
                    (
                        "IMG_2911-6g3_jpg.rf.kbe3.jpg",
                        ["0 0.5 0.5 0.2 0.2", "1 0.5 0.5 0.1 0.1"],
                    ),
                    ("auto_a.jpg", ["1 0.5 0.5 0.2 0.2"]),
                ],
                "test": [("auto_b.jpg", ["0 0.5 0.5 0.2 0.2"])],
            },
        )

    def _write_metadata(
        self,
        tmp: Path,
        *,
        reverse_physical: bool = False,
    ) -> tuple[Path, Path, Path]:
        rows = [
            _manual_row("IMG_2911-6g3_jpg.rf.0bos.jpg"),
            _manual_row("IMG_2911-6g3_jpg.rf.IN7.jpg"),
            _automated_row("IMG_2911-6g3_jpg.rf.kbe3.jpg"),
        ]
        if reverse_physical:
            rows.reverse()
        physical = write_csv(tmp / "physical_groups.csv", PHYSICAL_COLUMNS, rows)
        decisions = write_csv(tmp / "grouping_decisions.csv", DECISION_COLUMNS, [])
        near_duplicates = write_csv(
            tmp / "perceptual_duplicates.csv",
            NEAR_DUPLICATE_COLUMNS,
            [
                {"image_a": "auto_a.jpg", "image_b": "auto_b.jpg", "distance": "1"},
                {"image_a": "unknown_a.jpg", "image_b": "auto_a.jpg", "distance": "0"},
                {"image_a": "73_10_JPG_jpg.rf.aaa.jpg", "image_b": "auto_a.jpg", "distance": "5"},
            ],
        )
        return physical, decisions, near_duplicates

    def test_combines_physical_heuristic_and_perceptual_groups(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = self._build_dataset(tmp_path / "dataset")
            physical, decisions, near_duplicates = self._write_metadata(tmp_path)

            result = build_grouping(
                dataset,
                physical_groups_csv=physical,
                grouping_decisions_csv=decisions,
                near_duplicates_csv=near_duplicates,
            )

            self.assertEqual(result.error_conflicts, [])
            assignments = result.assignments
            img_group = assignments["IMG_2911-6g3_jpg.rf.0bos.jpg"]
            self.assertEqual(assignments["IMG_2911-6g3_jpg.rf.IN7.jpg"], img_group)
            self.assertEqual(assignments["IMG_2911-6g3_jpg.rf.kbe3.jpg"], img_group)

            self.assertEqual(
                assignments["73_10_JPG_jpg.rf.aaa.jpg"],
                assignments["73_11_JPG_jpg.rf.bbb.jpg"],
            )
            self.assertEqual(assignments["auto_a.jpg"], assignments["auto_b.jpg"])
            self.assertEqual(len(set(assignments.values())), 4)
            self.assertNotIn(
                assignments["lonely.jpg"],
                {img_group, assignments["auto_a.jpg"]},
            )

            aircraft = result.groups[img_group]
            self.assertEqual(aircraft.physical_group_ids, ("aircraft_001",))
            self.assertEqual(aircraft.observation_ids, ("damage_observation_001",))
            self.assertEqual(aircraft.source_splits, ("train", "valid"))
            self.assertIn("physical_group", aircraft.methods)

            heuristic_group = result.groups[assignments["73_10_JPG_jpg.rf.aaa.jpg"]]
            self.assertIn("filename_heuristic", heuristic_group.methods)

            auto_group = result.groups[assignments["auto_a.jpg"]]
            self.assertIn("perceptual_duplicate", auto_group.methods)
            self.assertEqual(auto_group.source_splits, ("valid", "test"))

            lonely = result.groups[assignments["lonely.jpg"]]
            self.assertEqual(lonely.methods, ("singleton",))
            self.assertEqual(lonely.size, 1)

            self.assertEqual(result.stats["images"], 8)
            self.assertEqual(result.stats["groups"], 4)
            self.assertEqual(result.stats["physical_groups"], 1)
            self.assertEqual(result.stats["observations"], 1)
            self.assertEqual(result.stats["images_with_physical_group"], 3)
            self.assertEqual(result.stats["heuristic_edges"], 1)
            self.assertEqual(result.stats["perceptual_duplicate_edges"], 1)
            self.assertEqual(result.stats["near_duplicate_pairs_used"], 1)
            self.assertEqual(result.stats["near_duplicate_pairs_unmatched"], 1)
            self.assertEqual(
                result.stats["near_duplicate_pairs_ignored_distance"], 1
            )
            self.assertEqual(result.stats["source_groups_crossing_splits"], 2)

            leaking_groups = {leak["group_id"] for leak in result.source_leaks}
            self.assertEqual(
                leaking_groups,
                {img_group, assignments["auto_a.jpg"]},
            )

            # Déterminisme : même résultat avec lignes physiques réordonnées.
            reversed_physical, _, _ = self._write_metadata(
                tmp_path / "reversed", reverse_physical=True
            )
            reversed_result = build_grouping(
                dataset,
                physical_groups_csv=reversed_physical,
                grouping_decisions_csv=decisions,
                near_duplicates_csv=near_duplicates,
            )
            self.assertEqual(result.assignments, reversed_result.assignments)
            self.assertEqual(result.groups, reversed_result.groups)

            # Rapports d'audit déterministes.
            reports_a = export_grouping_reports(result, tmp_path / "reports_a")
            reports_b = export_grouping_reports(result, tmp_path / "reports_b")
            self.assertEqual(
                set(reports_a), {"groups", "conflicts", "review", "report"}
            )
            for key in reports_a:
                self.assertTrue(reports_a[key].is_file())
                self.assertEqual(
                    reports_a[key].read_bytes(), reports_b[key].read_bytes()
                )

            groups_text = reports_a["groups"].read_text(encoding="utf-8-sig")
            self.assertIn("aircraft_001", groups_text)

    def test_metadata_conflicts_and_low_confidence_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = create_yolo_dataset(
                tmp_path / "dataset",
                {
                    "train": [
                        ("a.jpg", ["0 0.5 0.5 0.2 0.2"]),
                        ("b.jpg", ["0 0.5 0.5 0.2 0.2"]),
                        ("c.jpg", ["0 0.5 0.5 0.2 0.2"]),
                        ("d.jpg", ["0 0.5 0.5 0.2 0.2"]),
                        ("e.jpg", ["0 0.5 0.5 0.2 0.2"]),
                    ],
                    "valid": [],
                    "test": [],
                },
            )
            rows = [
                _manual_row("a", physical_group_id="g1", observation_id="o1"),
                _manual_row(
                    "unknown.jpg",
                    physical_group_id="g2",
                    observation_id="o2",
                ),
                _manual_row(
                    "b.jpg",
                    physical_group_id="g2",
                    observation_id="o2",
                    reviewed_by="",
                ),
                _manual_row(
                    "c.jpg",
                    physical_group_id="g2",
                    observation_id="o2",
                    confidence="low",
                ),
                _manual_row(
                    "d.jpg",
                    physical_group_id="g2",
                    observation_id="o2",
                    relation="near_duplicate",
                    source="visual_registration",
                    reviewed_by="automated",
                    method="",
                    score="",
                    threshold="",
                ),
                _manual_row(
                    "a.jpg",
                    physical_group_id="g3",
                    observation_id="o3",
                ),
                _automated_row(
                    "e.jpg",
                    score="0.50",
                    threshold="0.80",
                ),
            ]
            physical = write_csv(tmp_path / "physical.csv", PHYSICAL_COLUMNS, rows)

            result = build_grouping(dataset, physical_groups_csv=physical)

            codes = {conflict.code for conflict in result.error_conflicts}
            self.assertEqual(
                codes,
                {
                    "unknown_image",
                    "manual_decision_without_reviewer",
                    "automated_link_missing_evidence",
                    "conflicting_physical_assignment",
                    "automated_link_below_threshold",
                },
            )
            self.assertEqual(
                set(result.physical_by_image), {"a.jpg"}
            )
            self.assertEqual(
                result.physical_by_image["a.jpg"].physical_group_id, "g1"
            )
            self.assertIn(
                "low_confidence_physical_link",
                {item.code for item in result.review_items},
            )

            with self.assertRaises(GroupingMetadataError):
                build_split_manifest(result)
            # En mode non strict, le manifeste reste calculable pour diagnostic.
            build = build_split_manifest(result, strict=False)
            self.assertTrue(build.validation.is_valid)

            # Un dataset de moins de 3 groupes ne peut pas remplir 3 splits.
            tiny = create_yolo_dataset(
                tmp_path / "tiny",
                {
                    "train": [("x.jpg", ["0 0.5 0.5 0.2 0.2"])],
                    "valid": [("y.jpg", ["0 0.5 0.5 0.2 0.2"])],
                    "test": [],
                },
            )
            tiny_result = build_grouping(tiny)
            with self.assertRaises(SplitError):
                build_split_manifest(tiny_result)

    def test_pair_decisions_merge_no_merge_and_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = create_yolo_dataset(
                tmp_path / "dataset",
                {
                    "train": [
                        ("a.jpg", ["0 0.5 0.5 0.2 0.2"]),
                        ("b.jpg", ["0 0.5 0.5 0.2 0.2"]),
                        ("c.jpg", ["0 0.5 0.5 0.2 0.2"]),
                        ("d.jpg", ["0 0.5 0.5 0.2 0.2"]),
                    ],
                    "valid": [],
                    "test": [],
                },
            )
            near_duplicates = write_csv(
                tmp_path / "near.csv",
                NEAR_DUPLICATE_COLUMNS,
                [{"image_a": "a.jpg", "image_b": "b.jpg", "distance": "0"}],
            )
            decisions = write_csv(
                tmp_path / "decisions.csv",
                DECISION_COLUMNS,
                [
                    {
                        "decision_id": "d1",
                        "image_a": "a.jpg",
                        "image_b": "b.jpg",
                        "decision": "no_merge",
                        "relation": "visually_similar_but_different",
                        "source": "manual",
                        "confidence": "high",
                        "reviewed_by": "human",
                        "notes": "",
                    },
                    {
                        "decision_id": "d2",
                        "image_a": "c.jpg",
                        "image_b": "d.jpg",
                        "decision": "merge",
                        "relation": "same_damage_different_view",
                        "source": "manual",
                        "confidence": "high",
                        "reviewed_by": "human",
                        "notes": "",
                    },
                    {
                        "decision_id": "d3",
                        "image_a": "a.jpg",
                        "image_b": "c.jpg",
                        "decision": "merge",
                        "relation": "same_damage_different_view",
                        "source": "manual",
                        "confidence": "low",
                        "reviewed_by": "human",
                        "notes": "",
                    },
                ],
            )

            result = build_grouping(
                dataset,
                near_duplicates_csv=near_duplicates,
                grouping_decisions_csv=decisions,
            )

            self.assertNotEqual(result.assignments["a.jpg"], result.assignments["b.jpg"])
            self.assertEqual(result.assignments["c.jpg"], result.assignments["d.jpg"])
            self.assertNotEqual(result.assignments["a.jpg"], result.assignments["c.jpg"])
            self.assertIn(
                "forbidden_merge_violated",
                {c.code for c in result.error_conflicts},
            )
            self.assertIn(
                "pair_decision_needs_review",
                {item.code for item in result.review_items},
            )

    def test_missing_required_column_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = create_yolo_dataset(
                tmp_path / "dataset",
                {
                    "train": [("a.jpg", ["0 0.5 0.5 0.2 0.2"])],
                    "valid": [],
                    "test": [],
                },
            )
            bad_csv = write_csv(
                tmp_path / "bad.csv",
                ["image", "physical_group_id", "relation", "source"],
                [],
            )
            with self.assertRaises(ValueError) as context:
                build_grouping(dataset, physical_groups_csv=bad_csv)
            self.assertIn("observation_id", str(context.exception))


if __name__ == "__main__":
    unittest.main()
