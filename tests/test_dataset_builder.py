"""Tests unitaires du constructeur de nouvelle version de dataset."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ml.prefect.vision.dataset_builder import (
    DATA_YAML_FILENAME,
    PROVENANCE_FILENAME,
    build_dataset,
    resolve_build_target,
    summarize_build,
)
from ml.prefect.vision.grouping import PHYSICAL_REQUIRED_COLUMNS, build_grouping
from ml.prefect.vision.split_builder import (
    MANIFEST_COLUMNS,
    SPLIT_NAMES,
    SplitParameters,
    build_split_manifest,
    export_split_manifest,
    read_manifest,
)
from tests.helpers import create_yolo_dataset, write_csv

PHYSICAL_COLUMNS = [
    *PHYSICAL_REQUIRED_COLUMNS,
    "notes",
    "method",
    "score",
    "threshold",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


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


class DatasetBuilderTests(unittest.TestCase):
    def _build_source(self, root: Path) -> Path:
        dataset = create_yolo_dataset(
            root,
            {
                "train": [
                    ("a.jpg", ["0 0.5 0.5 0.3 0.3"]),
                    ("b.jpg", []),
                    ("g_a.jpg", ["0 0.5 0.5 0.3 0.3"]),
                ],
                "valid": [
                    ("g_b.jpg", ["0 0.5 0.5 0.3 0.3"]),
                    ("c.jpg", ["1 0.5 0.5 0.3 0.3"]),
                ],
                "test": [
                    ("d.jpg", ["0 0.5 0.5 0.3 0.3", "1 0.2 0.2 0.2 0.2"]),
                ],
            },
        )
        (dataset / "data.yaml").write_text(
            "path: synthetic\n"
            "train: train/images\n"
            "val: valid/images\n"
            "test: test/images\n"
            "nc: 2\n"
            "names:\n"
            "  0: crack\n"
            "  1: dent\n",
            encoding="utf-8",
        )
        return dataset

    def _build_bundle(self, tmp_path: Path) -> tuple[Path, Path, Path]:
        dataset = self._build_source(tmp_path / "source" / "aircraft_damage_detection_v2")
        physical = write_csv(
            tmp_path / "metadata" / "physical_groups.csv",
            PHYSICAL_COLUMNS,
            [_physical_row("g_a.jpg"), _physical_row("g_b.jpg")],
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

    def test_dry_run_plans_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset, manifest, summary = self._build_bundle(tmp_path)
            before = _snapshot(dataset)
            target = tmp_path / "output" / "aircraft_damage_detection_v3"

            result = build_dataset(dataset, manifest, target, dry_run=True)

            self.assertTrue(result.is_valid)
            self.assertEqual(result.validation.errors, [])
            self.assertEqual(result.errors, [])
            self.assertTrue(result.dry_run)
            self.assertFalse(result.target_created)
            self.assertFalse(target.exists())
            self.assertFalse(target.parent.exists())
            self.assertEqual(result.summary_path, summary.resolve())
            self.assertEqual(result.manifest_sha256, _sha256(manifest))
            self.assertEqual(result.manifest_sha256, hashlib.sha256(manifest.read_bytes()).hexdigest())
            self.assertIn(manifest.name, result.input_sha256)
            self.assertIn(summary.name, result.input_sha256)
            self.assertIn("source_data.yaml", result.input_sha256)
            self.assertEqual(result.input_sha256[summary.name], _sha256(summary))
            self.assertEqual(
                result.input_sha256["source_data.yaml"],
                _sha256(dataset / "data.yaml"),
            )

            self.assertEqual(len(result.files), 6)
            split_order = {split: index for index, split in enumerate(SPLIT_NAMES)}
            order_keys = [
                (split_order[item.split], item.image.lower()) for item in result.files
            ]
            self.assertEqual(order_keys, sorted(order_keys))
            for item in result.files:
                self.assertEqual(item.target_image_path, f"{item.split}/images/{item.image}")
                self.assertEqual(
                    item.target_label_path,
                    f"{item.split}/labels/{Path(item.image).stem}.txt",
                )
                self.assertEqual(item.image_sha256, _sha256(item.source_image_path))
                self.assertEqual(item.label_sha256, _sha256(item.source_label_path))
                self.assertGreater(item.image_bytes, 0)
                self.assertGreaterEqual(item.label_bytes, 0)

            totals = result.stats["totals"]
            self.assertEqual(totals["images"], 6)
            self.assertEqual(totals["groups"], 5)
            self.assertEqual(totals["physical_groups"], 1)
            self.assertEqual(totals["observations"], 1)
            self.assertEqual(totals["cracks"], 4)
            self.assertEqual(totals["dents"], 2)
            self.assertEqual(totals["annotations"], 6)
            self.assertEqual(totals["empty_labels"], 1)
            self.assertEqual(
                totals["image_bytes"],
                sum(item.image_bytes for item in result.files),
            )
            self.assertEqual(
                totals["label_bytes"],
                sum(item.label_bytes for item in result.files),
            )
            per_split = result.stats["per_split"]
            self.assertEqual(set(per_split), set(SPLIT_NAMES))
            self.assertEqual(sum(v["images"] for v in per_split.values()), 6)
            self.assertEqual(sum(v["groups"] for v in per_split.values()), 5)
            self.assertEqual(sum(v["cracks"] for v in per_split.values()), 4)
            self.assertEqual(sum(v["dents"] for v in per_split.values()), 2)
            self.assertEqual(sum(v["empty_labels"] for v in per_split.values()), 1)

            text = summarize_build(result)
            self.assertIn("SIMULATION (--dry-run)", text)
            self.assertIn("Statut      : OK", text)
            self.assertIn("Simulation terminée : aucun fichier écrit.", text)
            self.assertEqual(_snapshot(dataset), before)
            self.assertEqual(list(tmp_path.rglob(".*.tmp-*")), [])

    def test_actual_build_creates_verified_copy_provenance_and_data_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset, manifest, summary = self._build_bundle(tmp_path)
            before = _snapshot(dataset)
            rows = read_manifest(manifest)
            target = tmp_path / "output" / "aircraft_damage_detection_v3"

            result = build_dataset(dataset, manifest, target)

            self.assertTrue(result.is_valid)
            self.assertTrue(result.target_created)
            self.assertFalse(result.dry_run)
            self.assertTrue(target.is_dir())
            self.assertEqual(result.data_yaml_path, target / DATA_YAML_FILENAME)
            self.assertEqual(result.provenance_path, target / PROVENANCE_FILENAME)
            self.assertEqual(
                result.provenance_sha256, _sha256(result.provenance_path)
            )
            self.assertEqual(_snapshot(dataset), before)

            for split in SPLIT_NAMES:
                expected_images = {
                    row["image"] for row in rows if row["new_split"] == split
                }
                image_dir = target / split / "images"
                label_dir = target / split / "labels"
                self.assertEqual(
                    {path.name for path in image_dir.iterdir()}, expected_images
                )
                self.assertEqual(
                    {path.stem for path in label_dir.iterdir()},
                    {Path(name).stem for name in expected_images},
                )
                for name in expected_images:
                    source_image = dataset / next(
                        row["source_split"] for row in rows if row["image"] == name
                    ) / "images" / name
                    target_image = image_dir / name
                    source_label = source_image.parent.parent / "labels" / (
                        Path(name).stem + ".txt"
                    )
                    target_label = label_dir / (Path(name).stem + ".txt")
                    self.assertEqual(target_image.read_bytes(), source_image.read_bytes())
                    self.assertEqual(target_label.read_bytes(), source_label.read_bytes())

            data_yaml_text = (target / DATA_YAML_FILENAME).read_text(encoding="utf-8")
            self.assertEqual(
                data_yaml_text,
                "\n".join(
                    [
                        f"path: {target.resolve().as_posix()}",
                        "train: train/images",
                        "val: valid/images",
                        "test: test/images",
                        "nc: 2",
                        "names:",
                        "  0: crack",
                        "  1: dent",
                    ]
                )
                + "\n",
            )

            provenance = json.loads(
                (target / PROVENANCE_FILENAME).read_text(encoding="utf-8")
            )
            self.assertEqual(provenance["schema_version"], "1.0")
            self.assertEqual(provenance["dataset_version"], "aircraft_damage_detection_v3")
            self.assertFalse(provenance["dry_run"])
            self.assertEqual(provenance["source_dataset"], dataset.resolve().as_posix())
            self.assertEqual(provenance["manifest_sha256"], _sha256(manifest))
            self.assertEqual(provenance["summary_sha256"], _sha256(summary))
            self.assertEqual(
                provenance["data_yaml_sha256"],
                _sha256(target / DATA_YAML_FILENAME),
            )
            self.assertEqual(provenance["stats"]["totals"]["images"], 6)
            self.assertEqual(provenance["stats"]["totals"]["cracks"], 4)
            self.assertEqual(len(provenance["files"]), 6)
            for entry in provenance["files"]:
                image_path = target / entry["image_path"]
                label_path = target / entry["label_path"]
                self.assertTrue(image_path.is_file())
                self.assertTrue(label_path.is_file())
                self.assertEqual(entry["image_sha256"], _sha256(image_path))
                self.assertEqual(entry["label_sha256"], _sha256(label_path))
                self.assertEqual(entry["image_bytes"], image_path.stat().st_size)
                self.assertEqual(entry["label_bytes"], label_path.stat().st_size)
                self.assertIn(entry["group_id"], {row["group_id"] for row in rows})

            text = summarize_build(result)
            self.assertIn("ÉCRITURE", text)
            self.assertIn("Dataset créé :", text)
            self.assertIn(str(result.provenance_path), text)

            # Une seconde construction sur la même cible est refusée.
            result_again = build_dataset(dataset, manifest, target)
            self.assertFalse(result_again.is_valid)
            self.assertFalse(result_again.target_created)
            self.assertTrue(
                any("existe déjà" in error for error in result_again.errors)
            )
            self.assertEqual(
                json.loads(
                    (target / PROVENANCE_FILENAME).read_text(encoding="utf-8")
                ),
                provenance,
            )

    def test_refuses_existing_target_inside_source_and_cleans_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset, manifest, _summary = self._build_bundle(tmp_path)
            before = _snapshot(dataset)

            existing = tmp_path / "existing_dataset"
            existing.mkdir()
            sentinel = existing / "sentinel.txt"
            sentinel.write_text("ne pas écraser", encoding="utf-8")
            result = build_dataset(dataset, manifest, existing)
            self.assertFalse(result.is_valid)
            self.assertFalse(result.target_created)
            self.assertTrue(any("existe déjà" in error for error in result.errors))
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "ne pas écraser")
            self.assertEqual([path.name for path in existing.iterdir()], ["sentinel.txt"])
            self.assertEqual(list(tmp_path.rglob(".*.tmp-*")), [])

            inside = dataset / "aircraft_damage_detection_v3"
            result_inside = build_dataset(dataset, manifest, inside)
            self.assertFalse(result_inside.is_valid)
            self.assertFalse(result_inside.target_created)
            self.assertTrue(
                any("à l'intérieur de la source" in error for error in result_inside.errors)
            )
            self.assertFalse(inside.exists())
            self.assertEqual(_snapshot(dataset), before)

            # Échec en cours de copie : la cible n'existe pas et le staging est nettoyé.
            failure_parent = tmp_path / "out_fail"
            target_bad = failure_parent / "aircraft_damage_detection_v3"
            with mock.patch(
                "ml.prefect.vision.dataset_builder.shutil.copy2",
                side_effect=OSError("disque plein"),
            ):
                with self.assertRaises(OSError):
                    build_dataset(dataset, manifest, target_bad)
            self.assertFalse(target_bad.exists())
            self.assertTrue(failure_parent.is_dir())
            self.assertEqual(list(failure_parent.iterdir()), [])
            self.assertEqual(_snapshot(dataset), before)

    def test_invalid_manifest_and_summary_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset, manifest, summary = self._build_bundle(tmp_path)
            rows = read_manifest(manifest)

            # 1. Fuite de groupe.
            leaked = copy.deepcopy(rows)
            leaked[1]["group_id"] = leaked[0]["group_id"]
            leaked[1]["new_split"] = (
                "test" if leaked[0]["new_split"] != "test" else "train"
            )
            leak_manifest = write_csv(
                tmp_path / "cases" / "leak.csv", MANIFEST_COLUMNS, leaked
            )
            target_leak = tmp_path / "targets" / "leak"
            result = build_dataset(dataset, leak_manifest, target_leak)
            self.assertFalse(result.is_valid)
            self.assertFalse(target_leak.exists())
            validation_text = "\n".join(result.validation.errors)
            self.assertIn("réparti sur plusieurs splits", validation_text)

            # 2. Compteurs incohérents avec les annotations réelles.
            wrong_counts = copy.deepcopy(rows)
            wrong_counts[0]["crack_count"] = str(
                int(wrong_counts[0]["crack_count"]) + 1
            )
            counts_manifest = write_csv(
                tmp_path / "cases" / "counts.csv", MANIFEST_COLUMNS, wrong_counts
            )
            target_counts = tmp_path / "targets" / "counts"
            result = build_dataset(dataset, counts_manifest, target_counts)
            self.assertFalse(result.is_valid)
            self.assertFalse(target_counts.exists())
            self.assertTrue(any("compteurs" in error for error in result.errors))

            # 3. source_split / image_path incohérents.
            wrong_paths = copy.deepcopy(rows)
            wrong_paths[0]["source_split"] = (
                "test" if wrong_paths[0]["source_split"] != "test" else "train"
            )
            wrong_paths[0]["image_path"] = "train/images/INTROUVABLE.jpg"
            paths_manifest = write_csv(
                tmp_path / "cases" / "paths.csv", MANIFEST_COLUMNS, wrong_paths
            )
            target_paths = tmp_path / "targets" / "paths"
            result = build_dataset(dataset, paths_manifest, target_paths)
            self.assertFalse(result.is_valid)
            self.assertFalse(target_paths.exists())
            path_errors = "\n".join(result.errors)
            self.assertIn("source_split", path_errors)
            self.assertIn("image_path", path_errors)

            # 4. Résumé JSON avec un SHA-256 différent.
            bad_summary = tmp_path / "cases" / "bad_summary.json"
            bad_summary.write_text(
                json.dumps({"manifest_sha256": "0" * 64, "stats": {}}),
                encoding="utf-8",
            )
            target_summary = tmp_path / "targets" / "summary"
            result = build_dataset(
                dataset, manifest, target_summary, summary_path=bad_summary
            )
            self.assertFalse(result.is_valid)
            self.assertFalse(target_summary.exists())
            self.assertTrue(
                any(
                    "SHA-256 du manifeste différent du résumé JSON" in error
                    for error in result.errors
                )
            )

            # 5. Résumé sans champ manifest_sha256.
            no_sha_summary = tmp_path / "cases" / "no_sha_summary.json"
            no_sha_summary.write_text(json.dumps({"stats": {}}), encoding="utf-8")
            result = build_dataset(
                dataset,
                manifest,
                tmp_path / "targets" / "no_sha",
                summary_path=no_sha_summary,
            )
            self.assertFalse(result.is_valid)
            self.assertTrue(
                any("sans champ 'manifest_sha256'" in error for error in result.errors)
            )

            # 6. Fichiers d'entrée absents.
            with self.assertRaises(FileNotFoundError):
                build_dataset(dataset, manifest, tmp_path / "x", summary_path=tmp_path / "missing.json")
            with self.assertRaises(FileNotFoundError):
                build_dataset(tmp_path / "missing_source", manifest, tmp_path / "x")
            with self.assertRaises(FileNotFoundError):
                build_dataset(dataset, tmp_path / "missing_manifest.csv", tmp_path / "x")

            # Le résumé valide reste accepté (auto-détecté).
            target_ok = tmp_path / "targets" / "ok"
            result_ok = build_dataset(dataset, manifest, target_ok)
            self.assertTrue(result_ok.is_valid)
            self.assertEqual(result_ok.summary_path, summary.resolve())

    def test_resolve_build_target_rejects_missing_or_historical_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            processed = tmp_path / "processed"
            self.assertEqual(
                resolve_build_target(
                    version="v3", processed_vision=processed
                ),
                processed / "aircraft_damage_detection_v3",
            )
            self.assertEqual(
                resolve_build_target(
                    version="v12", processed_vision=processed
                ),
                processed / "aircraft_damage_detection_v12",
            )
            explicit = tmp_path / "custom_target"
            self.assertEqual(
                resolve_build_target(output=explicit),
                explicit,
            )
            self.assertEqual(
                resolve_build_target(
                    version="v3",
                    output=explicit,
                    processed_vision=processed,
                ),
                explicit,
            )
            for version in ("v2", "v1", "3", "latest"):
                with self.assertRaises(ValueError):
                    resolve_build_target(
                        version=version, processed_vision=processed
                    )
            with self.assertRaises(ValueError):
                resolve_build_target()
            with self.assertRaises(ValueError):
                resolve_build_target(version="v3")


if __name__ == "__main__":
    unittest.main()
