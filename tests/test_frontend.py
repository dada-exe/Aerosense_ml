"""Tests unitaires des utilitaires du frontend Streamlit."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from tests.helpers import create_yolo_dataset, write_csv

try:
    from frontend.utils import data as frontend_data
    from frontend.utils import formatting as frontend_formatting

    HAS_FRONTEND_DEPS = True
except ImportError:  # pragma: no cover - dépend de l'environnement
    frontend_data = None  # type: ignore[assignment]
    frontend_formatting = None  # type: ignore[assignment]
    HAS_FRONTEND_DEPS = False


@unittest.skipUnless(HAS_FRONTEND_DEPS, "dépendances frontend absentes")
class FrontendFormattingTests(unittest.TestCase):
    def test_formatting_helpers(self) -> None:
        fmt = frontend_formatting
        assert fmt is not None
        self.assertEqual(fmt.format_int(3173), "3 173")
        self.assertEqual(fmt.format_int(None), "—")
        self.assertEqual(fmt.format_metric(0.10803), "0.108")
        self.assertEqual(fmt.format_metric(None), "—")
        self.assertEqual(fmt.format_percent(0.7), "70.0 %")
        self.assertEqual(fmt.format_duration(45), "45 s")
        self.assertEqual(fmt.format_duration(125), "2.1 min")
        self.assertEqual(fmt.format_duration(3720), "1 h 02 min")
        self.assertEqual(fmt.split_label("valid"), "Validation")
        self.assertEqual(fmt.split_label("autre"), "autre")


@unittest.skipUnless(HAS_FRONTEND_DEPS, "dépendances frontend absentes")
class FrontendDataTests(unittest.TestCase):
    def _build_workspace(self, root: Path) -> Path:
        dataset = root / "data" / "processed" / "vision" / (
            "aircraft_damage_detection_v2"
        )
        create_yolo_dataset(
            dataset,
            {
                "train": [("a.jpg", ["0 0.5 0.5 0.2 0.2"])],
                "valid": [("b.jpg", ["1 0.4 0.4 0.2 0.2", "1 0.6 0.6 0.1 0.1"])],
                "test": [],
            },
        )
        (dataset / "data.yaml").write_text(
            "path: .\ntrain: train/images\nval: valid/images\n"
            "test: test/images\nnames: [crack, dent]\n",
            encoding="utf-8",
        )
        manifest = root / "data" / "metadata" / "vision" / "split_manifest.csv"
        write_csv(
            manifest,
            [
                "image",
                "source_split",
                "new_split",
                "group_id",
                "physical_group_ids",
                "observation_ids",
                "methods",
                "crack_count",
                "dent_count",
                "image_path",
                "label_path",
            ],
            [
                {
                    "image": "a.jpg",
                    "source_split": "train",
                    "new_split": "train",
                    "group_id": "group_0001",
                    "crack_count": 1,
                    "dent_count": 0,
                    "image_path": "train/images/a.jpg",
                    "label_path": "train/labels/a.txt",
                },
                {
                    "image": "b.jpg",
                    "source_split": "valid",
                    "new_split": "valid",
                    "group_id": "group_0002",
                    "crack_count": 0,
                    "dent_count": 2,
                    "image_path": "valid/images/b.jpg",
                    "label_path": "valid/labels/b.txt",
                },
            ],
        )
        return dataset

    def test_dataset_summary_and_annotated_gallery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_workspace(root)
            summary = frontend_data.dataset_summary(root=str(root))
            self.assertEqual(summary["total_images"], 2)
            self.assertEqual(summary["total_groups"], 2)
            self.assertEqual(summary["total_boxes"], 3)
            self.assertEqual(summary["classes"], ["crack", "dent"])
            self.assertEqual(summary["class_counts"], {"crack": 1, "dent": 2})
            self.assertEqual(summary["splits"]["train"]["images"], 1)
            self.assertEqual(summary["splits"]["valid"]["boxes"], 2)
            self.assertTrue(summary["manifest_available"])

            manifest = frontend_data.load_manifest(root=str(root))
            self.assertEqual(len(manifest), 2)

            records = frontend_data.sample_annotated_images(
                "train", "crack", 3, 42, root=str(root)
            )
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["image_name"], "a.jpg")
            self.assertEqual(records[0]["boxes"], 1)
            image_bytes = frontend_data.annotated_image_bytes(
                records[0]["image_path"],
                records[0]["label_path"],
                ("crack", "dent"),
            )
            self.assertIsNotNone(image_bytes)
            assert image_bytes is not None
            self.assertTrue(image_bytes.startswith(b"\x89PNG"))

            empty_records = frontend_data.sample_annotated_images(
                "valid", "crack", 3, 42, root=str(root)
            )
            self.assertEqual(empty_records, [])

    def test_training_evaluation_prediction_and_quality_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "runs" / "vision"
            run_dir = runs / "yolo_test"
            run_dir.mkdir(parents=True)
            (run_dir / "results.csv").write_text(
                "epoch,time,metrics/precision(B),metrics/recall(B),"
                "metrics/mAP50(B),metrics/mAP50-95(B),train/box_loss,val/box_loss\n"
                "1,60,0.4,0.2,0.10,0.05,2.0,2.1\n"
                "2,120,0.5,0.3,0.25,0.12,1.8,1.9\n",
                encoding="utf-8",
            )
            (run_dir / "args.yaml").write_text(
                yaml.safe_dump(
                    {
                        "model": "yolo11n.pt",
                        "epochs": 2,
                        "batch": 8,
                        "imgsz": 640,
                        "device": "cpu",
                        "seed": 42,
                    }
                ),
                encoding="utf-8",
            )
            runs_found = frontend_data.training_runs(root=str(root))
            self.assertEqual(len(runs_found), 1)
            run = runs_found[0]
            self.assertEqual(run["name"], "yolo_test")
            self.assertEqual(run["epochs_completed"], 2)
            self.assertEqual(run["best_epoch"], 2)
            self.assertAlmostEqual(run["map50_95"], 0.12)
            self.assertAlmostEqual(run["duration_minutes"], 2.0)
            self.assertEqual(len(frontend_data.run_curves("yolo_test", root=str(root))), 2)
            self.assertTrue(
                frontend_data.run_curves("../yolo_test", root=str(root)).empty
            )

            eval_dir = runs / "evaluation"
            eval_dir.mkdir(parents=True)
            plots_dir = eval_dir / "baseline"
            plots_dir.mkdir()
            (plots_dir / "confusion_matrix.png").write_bytes(b"\x89PNG\r\n")
            (eval_dir / "baseline.json").write_text(
                json.dumps(
                    {
                        "created_at": "2026-01-01T10:00:00+00:00",
                        "model": {"path": "weights/best.pt", "sha256": "abc123"},
                        "data": {"split": "test"},
                        "metrics": {
                            "metrics/precision(B)": 0.41,
                            "metrics/recall(B)": 0.25,
                            "metrics/mAP50(B)": 0.22,
                            "metrics/mAP50-95(B)": 0.11,
                        },
                        "save_dir": str(plots_dir),
                        "warnings": [],
                    }
                ),
                encoding="utf-8",
            )
            reports = frontend_data.evaluation_reports(root=str(root))
            self.assertEqual(len(reports), 1)
            report = reports[0]
            self.assertEqual(report["name"], "baseline")
            self.assertEqual(report["split"], "test")
            self.assertAlmostEqual(report["maps"]["map50_95"], 0.11)
            self.assertEqual(len(report["plots"]), 1)
            self.assertEqual(
                frontend_data.read_image_bytes(report["plots"][0]["path"]),
                b"\x89PNG\r\n",
            )

            pred_dir = runs / "predictions" / "run1"
            pred_dir.mkdir(parents=True)
            (pred_dir / "img.jpg").write_bytes(b"rendered")
            (pred_dir / "predictions.json").write_text(
                json.dumps(
                    {
                        "created_at": "2026-01-01T11:00:00+00:00",
                        "count": 1,
                        "source": "data/test/images",
                        "model": {"path": "weights/best.pt", "sha256": "abc123"},
                        "config": {"imgsz": 640, "conf": 0.25},
                        "predictions": [
                            {
                                "path": "data/test/images/img.jpg",
                                "detections": [
                                    {
                                        "class_name": "crack",
                                        "confidence": 0.8,
                                        "bbox_xyxy": [1, 2, 3, 4],
                                    },
                                    {
                                        "class_name": "dent",
                                        "confidence": 0.4,
                                        "bbox_xyxy": [2, 3, 4, 5],
                                    },
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            predictions = frontend_data.prediction_reports(root=str(root))
            self.assertEqual(len(predictions), 1)
            prediction = predictions[0]
            self.assertEqual(prediction["detections_count"], 2)
            self.assertEqual(prediction["class_counts"], {"crack": 1, "dent": 1})
            self.assertAlmostEqual(prediction["mean_confidence"], 0.6)
            self.assertEqual(
                prediction["images"][0]["rendered_path"],
                str(pred_dir / "img.jpg"),
            )

            exp_dir = runs / "experiments"
            exp_dir.mkdir(parents=True)
            (exp_dir / "yolo_test.json").write_text(
                json.dumps(
                    {
                        "logged_at": "2026-01-01T12:00:00+00:00",
                        "run": {
                            "name": "yolo_test",
                            "metrics": {
                                "best": {"map50_95": 0.12, "map50": 0.25},
                                "final": {"map50_95": 0.11},
                                "epochs_completed": 2,
                                "duration_seconds": 120,
                            },
                        },
                        "git": {
                            "commit": "abcdef123456",
                            "branch": "main",
                            "dirty": True,
                        },
                        "mlflow": {"status": "disabled"},
                        "dataset": {"data_yaml_sha256": "deadbeef"},
                    }
                ),
                encoding="utf-8",
            )
            records = frontend_data.experiment_records(root=str(root))
            self.assertEqual(len(records), 1)
            self.assertAlmostEqual(records[0]["best_map50_95"], 0.12)
            self.assertTrue(records[0]["dirty"])

            (runs / "dataset_audit").mkdir(parents=True)
            (runs / "dataset_audit" / "dataset_audit.json").write_text(
                json.dumps({"is_valid": True, "errors": [], "warnings": [1]}),
                encoding="utf-8",
            )
            (runs / "annotation_review").mkdir(parents=True)
            (runs / "annotation_review" / "annotation_review_summary.json").write_text(
                json.dumps(
                    {
                        "stats": {
                            "total_items": 5,
                            "geometric_anomalies": 2,
                            "empty_labels": 1,
                            "images_scanned": 10,
                        }
                    }
                ),
                encoding="utf-8",
            )
            (runs / "grouping_audit").mkdir(parents=True)
            (runs / "grouping_audit" / "grouping_report.json").write_text(
                json.dumps(
                    {
                        "stats": {
                            "conflicts_error": 0,
                            "conflicts_warning": 1,
                            "review_items": 3,
                            "source_groups_crossing_splits": 4,
                        }
                    }
                ),
                encoding="utf-8",
            )
            (runs / "anomaly_audit").mkdir(parents=True)
            (runs / "anomaly_audit" / "annotation_anomalies.csv").write_text(
                "image,code\nx.jpg,empty\n", encoding="utf-8"
            )
            quality = frontend_data.quality_summary(root=str(root))
            self.assertTrue(quality["audit"]["is_valid"])
            self.assertEqual(quality["review"]["total_items"], 5)
            self.assertEqual(quality["grouping"]["review_items"], 3)
            self.assertEqual(quality["anomalies_count"], 1)

    def test_missing_workspace_returns_empty_structures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = frontend_data.dataset_summary(root=str(root))
            self.assertEqual(summary["total_images"], 0)
            self.assertEqual(summary["splits"], {})
            self.assertEqual(frontend_data.training_runs(root=str(root)), [])
            self.assertEqual(frontend_data.evaluation_reports(root=str(root)), [])
            self.assertEqual(frontend_data.prediction_reports(root=str(root)), [])
            self.assertEqual(frontend_data.experiment_records(root=str(root)), [])
            quality = frontend_data.quality_summary(root=str(root))
            self.assertIsNone(quality["audit"])


if __name__ == "__main__":
    unittest.main()
