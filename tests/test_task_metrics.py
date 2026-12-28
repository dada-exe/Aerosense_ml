"""Tests des métriques locales des tâches et de l'observabilité."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

import main as cli
from ml.prefect.mlflow_utils.prometheus import (
    CONTENT_TYPE as PROMETHEUS_CONTENT_TYPE,
    format_prometheus_metrics,
)
from ml.prefect.mlflow_utils.task_metrics import (
    FILENAME,
    SCHEMA_VERSION,
    TaskMetricsError,
    format_task_metrics,
    read_task_runs,
    record_task_run,
    resolve_metrics_dir,
    summarize_task_runs,
)
from ml.prefect.vision.params import load_params
from tests.helpers import create_yolo_dataset

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
for candidate in (str(ROOT), str(BACKEND_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

try:
    from PIL import Image

    HAS_PIL = True
except ImportError:  # pragma: no cover - dépend de l'environnement
    Image = None  # type: ignore[assignment]
    HAS_PIL = False

try:
    from aerosense_api import services

    HAS_BACKEND = True
except Exception:  # pragma: no cover - dépend de l'environnement
    services = None  # type: ignore[assignment]
    HAS_BACKEND = False

try:
    import django
    from django.core.files.uploadedfile import SimpleUploadedFile
    from django.test import Client, override_settings

    HAS_DJANGO = True
except Exception:  # pragma: no cover - dépend de l'environnement
    django = None  # type: ignore[assignment]
    SimpleUploadedFile = None  # type: ignore[assignment]
    Client = None  # type: ignore[assignment]
    override_settings = None  # type: ignore[assignment]
    HAS_DJANGO = False


def _run_cli(arguments: list[str]) -> tuple[int, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        code = cli.main(arguments)
    return code, buffer.getvalue()


def _write_params_workspace(root: Path) -> Path:
    data = copy.deepcopy(dict(load_params(ROOT / "params.yaml").data))
    data["inference"]["model"] = "runs/model/weights/best.pt"
    path = root / "params.yaml"
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _make_backend_workspace(root: Path) -> Path:
    dataset = root / "data" / "processed" / "vision" / "dataset"
    create_yolo_dataset(
        dataset,
        {"train": [("a.jpg", ["0 0.5 0.5 0.2 0.2"])]},
    )
    (dataset / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: train/images\n"
        "test: train/images\nnames:\n  0: crack\n  1: dent\n",
        encoding="utf-8",
    )
    model = root / "runs" / "model" / "weights" / "best.pt"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"weights")
    params = {
        "inference": {
            "model": "runs/model/weights/best.pt",
            "imgsz": 640,
            "conf": 0.25,
            "iou": 0.7,
            "max_det": 300,
            "device": "cpu",
        },
        "evaluation": {"data": "data/processed/vision/dataset/data.yaml"},
    }
    (root / "params.yaml").write_text(
        yaml.safe_dump(params, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return model


def _write_history_record(
    history_dir: Path,
    *,
    analysis_id: str,
    created_at: str,
    images_count: int,
    detections_count: int,
    mean_confidence: float | None,
    class_counts: dict[str, int],
    model: dict,
) -> Path:
    history_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": "1.0",
        "type": "upload_prediction",
        "analysis_id": analysis_id,
        "created_at": created_at,
        "model": model,
        "images_count": images_count,
        "detections_count": detections_count,
        "mean_confidence": mean_confidence,
        "class_counts": class_counts,
    }
    path = history_dir / f"{analysis_id}.json"
    path.write_text(
        json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return path


class TaskMetricsCoreTests(unittest.TestCase):
    def test_resolve_metrics_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.dict(os.environ, {"TASK_METRICS_DIR": ""}):
                default = resolve_metrics_dir(root=root)
            self.assertEqual(
                default, (root / "storage" / "observability").resolve()
            )
            with mock.patch.dict(
                os.environ, {"TASK_METRICS_DIR": "custom/metrics"}
            ):
                self.assertEqual(
                    resolve_metrics_dir(root=root),
                    (root / "custom" / "metrics").resolve(),
                )
                self.assertEqual(
                    resolve_metrics_dir(root=root, metrics_dir="explicit/dir"),
                    (root / "explicit" / "dir").resolve(),
                )
            with mock.patch.dict(os.environ, {"TASK_METRICS_DIR": ""}):
                self.assertEqual(resolve_metrics_dir(root=root), default)

    def test_record_read_roundtrip_and_corrupt_lines_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metrics_dir = root / "metrics"
            first = record_task_run(
                "cli:training run",
                "ok",
                duration_ms=123.456,
                cpu_ms=45.67,
                exit_code=0,
                metadata={"execute": True, "nested": {"a": [1, 2]}},
                root=root,
                metrics_dir=metrics_dir,
                recorded_at="2026-01-01T10:00:00Z",
            )
            self.assertEqual(first["schema_version"], SCHEMA_VERSION)
            self.assertEqual(first["duration_ms"], 123.5)
            self.assertEqual(first["cpu_ms"], 45.7)
            self.assertEqual(first["metadata"]["nested"]["a"], [1, 2])

            second = record_task_run(
                "prediction.upload",
                "failed",
                duration_ms=10,
                error="x" * 1000,
                exit_code=1,
                root=root,
                metrics_dir=metrics_dir,
                recorded_at="2026-01-01T10:01:00Z",
            )
            self.assertEqual(len(second["error"]), 500)
            self.assertIsNone(second["cpu_ms"])

            target = metrics_dir / FILENAME
            with target.open("a", encoding="utf-8") as handle:
                handle.write("not-json\n")
                handle.write(
                    json.dumps({"schema_version": "9.9", "task": "x"}) + "\n"
                )
                handle.write(
                    json.dumps(
                        {
                            "schema_version": "1.0",
                            "recorded_at": "2026-01-01T10:02:00Z",
                            "task": "broken",
                            "status": "unknown",
                            "duration_ms": 1,
                        }
                    )
                    + "\n"
                )
                handle.write("\n")
            target.write_text(
                target.read_text(encoding="utf-8")
                + json.dumps(
                    {
                        "schema_version": "1.0",
                        "recorded_at": "2026-01-01T10:03:00Z",
                        "task": "cli:params check",
                        "status": "ok",
                        "exit_code": 0,
                        "duration_ms": 5,
                        "cpu_ms": None,
                        "error": None,
                        "metadata": {},
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            records = read_task_runs(root=root, metrics_dir=metrics_dir)
            self.assertEqual(len(records), 3)
            self.assertEqual(records[0]["task"], "cli:training run")
            self.assertEqual(records[1]["task"], "prediction.upload")
            self.assertEqual(records[2]["task"], "cli:params check")
            limited = read_task_runs(
                root=root, metrics_dir=metrics_dir, limit=2
            )
            self.assertEqual([item["task"] for item in limited], [
                "prediction.upload",
                "cli:params check",
            ])
            missing = read_task_runs(
                root=root, metrics_dir=root / "absent"
            )
            self.assertEqual(missing, [])

    def test_record_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [
                ({"task": "", "status": "ok"}, "texte non vide"),
                ({"task": "x\x01", "status": "ok"}, "caractère de contrôle"),
                ({"task": "x" * 130, "status": "ok"}, "dépasse"),
                ({"task": "x", "status": "bad"}, "Statut"),
                ({"task": "x", "status": "ok", "duration_ms": -1}, ">= 0"),
                ({"task": "x", "status": "ok", "duration_ms": True}, "nombre"),
                (
                    {"task": "x", "status": "ok", "duration_ms": float("nan")},
                    "fini",
                ),
                ({"task": "x", "status": "ok", "cpu_ms": "abc"}, "nombre"),
                ({"task": "x", "status": "ok", "exit_code": True}, "entier"),
                ({"task": "x", "status": "ok", "metadata": [1]}, "objet JSON"),
                (
                    {"task": "x", "status": "ok", "metadata": {"a": object()}},
                    "sérialisable",
                ),
            ]
            for arguments, expected in cases:
                with self.subTest(expected=expected, arguments=arguments):
                    payload = {"duration_ms": 1.0, **arguments}
                    with self.assertRaises(TaskMetricsError) as ctx:
                        record_task_run(
                            payload.pop("task"),
                            payload.pop("status"),
                            root=root,
                            metrics_dir=root / "metrics",
                            **payload,
                        )
                    self.assertIn(expected, str(ctx.exception))

            with self.assertRaises(TaskMetricsError):
                read_task_runs(
                    root=root, metrics_dir=root / "metrics", limit=0
                )
            with self.assertRaises(TaskMetricsError):
                read_task_runs(
                    root=root, metrics_dir=root / "metrics", limit=True
                )

            # Un fichier de métriques illisible (dossier à la place) échoue.
            broken = root / "broken"
            (broken / FILENAME).mkdir(parents=True)
            with self.assertRaises(TaskMetricsError):
                read_task_runs(root=root, metrics_dir=broken)
            (root / "blocked").write_text("file", encoding="utf-8")
            with self.assertRaises(TaskMetricsError):
                record_task_run(
                    "x",
                    "ok",
                    duration_ms=1,
                    root=root,
                    metrics_dir=root / "blocked" / "sub",
                )

    def test_summarize_and_format(self) -> None:
        records = [
            {
                "recorded_at": "2026-01-01T10:00:00Z",
                "task": "task-a",
                "status": "ok",
                "duration_ms": 100.0,
                "cpu_ms": 40.0,
                "error": None,
            },
            {
                "recorded_at": "2026-01-01T10:01:00Z",
                "task": "task-a",
                "status": "failed",
                "duration_ms": 300.0,
                "cpu_ms": None,
                "error": "boom",
            },
            {
                "recorded_at": "2026-01-01T10:02:00Z",
                "task": "task-b",
                "status": "error",
                "duration_ms": 200.0,
                "cpu_ms": 20.0,
                "error": "boom",
            },
            {
                "recorded_at": "2026-01-01T10:03:00Z",
                "task": "task-b",
                "status": "skipped",
                "duration_ms": 50.0,
                "cpu_ms": 10.0,
                "error": None,
            },
        ]
        summary = summarize_task_runs(records)
        self.assertEqual(summary["total"], 4)
        self.assertEqual(
            summary["status_counts"],
            {"ok": 1, "failed": 1, "error": 1, "skipped": 1},
        )
        self.assertEqual(summary["success_rate"], 0.25)
        self.assertEqual(summary["failure_rate"], 0.5)
        self.assertEqual(summary["duration_ms"]["mean"], 162.5)
        self.assertEqual(summary["duration_ms"]["p50"], 100.0)
        self.assertEqual(summary["duration_ms"]["p95"], 300.0)
        self.assertEqual(summary["duration_ms"]["max"], 300.0)
        self.assertEqual(summary["cpu_ms"]["mean"], 23.3)
        self.assertEqual(summary["errors"], {"boom": 2})

        task_a = summary["tasks"]["task-a"]
        self.assertEqual(task_a["runs"], 2)
        self.assertEqual(task_a["ok"], 1)
        self.assertEqual(task_a["failed"], 1)
        self.assertEqual(task_a["success_rate"], 0.5)
        self.assertEqual(task_a["failure_rate"], 0.5)
        self.assertEqual(task_a["duration_ms"]["mean"], 200.0)
        self.assertEqual(task_a["duration_ms"]["p50"], 100.0)
        self.assertEqual(task_a["duration_ms"]["p95"], 300.0)
        self.assertEqual(task_a["total_duration_ms"], 400.0)
        self.assertEqual(task_a["last_status"], "failed")
        self.assertEqual(task_a["last_run_at"], "2026-01-01T10:01:00Z")

        empty = summarize_task_runs([])
        self.assertEqual(empty["total"], 0)
        self.assertIsNone(empty["success_rate"])
        self.assertIsNone(empty["failure_rate"])
        self.assertEqual(empty["tasks"], {})
        self.assertEqual(empty["duration_ms"]["mean"], None)

        text = format_task_metrics(
            summary,
            source="storage/observability/task_runs.jsonl",
            recent=[records[-1]],
        )
        self.assertIn("MÉTRIQUES DES TÂCHES", text)
        self.assertIn("Source         : storage/observability/task_runs.jsonl", text)
        self.assertIn("ok=1 failed=1 error=1 skipped=1", text)
        self.assertIn("Taux réussite  : 25.00 % | Taux échec : 50.00 %", text)
        self.assertIn("Durée (ms)     : moyenne=162.5", text)
        self.assertIn("task-a", text)
        self.assertIn("2x boom", text)
        self.assertIn("Derniers enregistrements", text)
        empty_text = format_task_metrics(empty, source="absent")
        self.assertIn("Aucune tâche enregistrée", empty_text)

    def test_prometheus_metrics_format(self) -> None:
        task_name = 'cli:test "quote"\\slash'
        payload = {
            "generated_at": "2026-01-01T10:00:00Z",
            "tasks": {
                "total": 3,
                "status_counts": {
                    "ok": 2,
                    "failed": 1,
                    "error": 0,
                    "skipped": 0,
                },
                "success_rate": 0.6667,
                "failure_rate": 0.3333,
                "tasks": {
                    task_name: {
                        "runs": 3,
                        "ok": 2,
                        "failed": 1,
                        "error": 0,
                        "skipped": 0,
                        "success_rate": 0.6667,
                        "failure_rate": 0.3333,
                        "duration_ms": {
                            "mean": 120.5,
                            "p50": 100.0,
                            "p95": 200.0,
                            "max": 250.0,
                        },
                        "cpu_ms": {
                            "mean": 50.0,
                            "p50": None,
                            "p95": 80.0,
                            "max": 90.0,
                        },
                    }
                },
            },
            "task_metrics": {"records": 3},
            "predictions": {
                "analyses": 2,
                "images": 3,
                "detections": 4,
                "mean_confidence": 0.75,
                "class_counts": {"crack": 3, 'd"ent': 1},
                "model_versions": {"params": 1, "registry:v1": 1},
            },
            "model": {
                "source": "registry",
                "version": "v1",
                "name": "baseline-2",
                "file_name": "model.pt",
                "size_bytes": 1234,
            },
            "warnings": ["avertissement"],
        }
        text = format_prometheus_metrics(payload)
        lines = text.splitlines()
        self.assertTrue(text.endswith("\n"))
        self.assertNotIn("None", text)
        self.assertIn("# TYPE aerosense_tasks_records gauge", lines)
        self.assertIn("aerosense_tasks_records 3", lines)
        self.assertIn('aerosense_tasks_status{status="ok"} 2', lines)
        self.assertIn('aerosense_tasks_status{status="error"} 0', lines)
        self.assertIn("aerosense_tasks_success_rate 0.6667", lines)
        self.assertIn("aerosense_tasks_failure_rate 0.3333", lines)
        self.assertIn(
            r'aerosense_task_runs{status="ok",task="cli:test \"quote\"\\slash"} 2',
            lines,
        )
        self.assertIn(
            r'aerosense_task_success_rate{task="cli:test \"quote\"\\slash"} 0.6667',
            lines,
        )
        self.assertIn(
            r'aerosense_task_duration_milliseconds{stat="p95",task="cli:test \"quote\"\\slash"} 200',
            lines,
        )
        self.assertIn(
            r'aerosense_task_cpu_milliseconds{stat="mean",task="cli:test \"quote\"\\slash"} 50',
            lines,
        )
        self.assertNotIn(
            r'aerosense_task_cpu_milliseconds{stat="p50",task="cli:test \"quote\"\\slash"}',
            text,
        )
        self.assertIn("aerosense_predictions_analyses 2", lines)
        self.assertIn("aerosense_predictions_images 3", lines)
        self.assertIn("aerosense_predictions_detections 4", lines)
        self.assertIn("aerosense_predictions_mean_confidence 0.75", lines)
        self.assertIn(
            r'aerosense_prediction_class_detections{class="d\"ent"} 1', lines
        )
        self.assertIn(
            'aerosense_predictions_model_versions{model="registry:v1"} 1',
            lines,
        )
        self.assertIn(
            'aerosense_model_active_info{file_name="model.pt",name="baseline-2",source="registry",version="v1"} 1',
            lines,
        )
        self.assertIn("aerosense_model_file_size_bytes 1234", lines)
        self.assertIn("aerosense_observability_warnings 1", lines)
        self.assertIn(
            "aerosense_observability_generated_timestamp_seconds 1767261600",
            lines,
        )

        empty = format_prometheus_metrics({})
        self.assertTrue(empty.endswith("\n"))
        self.assertIn("aerosense_tasks_records 0", empty)
        self.assertIn("aerosense_predictions_analyses 0", empty)
        self.assertIn("aerosense_task_runs", empty)
        self.assertNotIn("aerosense_task_runs{", empty)
        empty_sample_lines = [
            line
            for line in empty.splitlines()
            if line and not line.startswith("#")
        ]
        self.assertFalse(
            any(
                line.startswith("aerosense_tasks_success_rate ")
                for line in empty_sample_lines
            )
        )
        self.assertFalse(
            any(
                line.startswith("aerosense_predictions_mean_confidence ")
                for line in empty_sample_lines
            )
        )
        self.assertFalse(
            any(
                line.startswith(
                    "aerosense_observability_generated_timestamp_seconds "
                )
                for line in empty_sample_lines
            )
        )
        self.assertTrue(PROMETHEUS_CONTENT_TYPE.startswith("text/plain;"))


class TaskMetricsCliTests(unittest.TestCase):
    def test_cli_records_success_failure_and_metrics_show(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            params = _write_params_workspace(root)
            metrics_dir = root / "metrics"
            prefix = ["--params", str(params)]
            with mock.patch.dict(
                os.environ, {"TASK_METRICS_DIR": str(metrics_dir)}
            ):
                code, output = _run_cli(prefix + ["params", "check"])
                self.assertEqual(code, 0, output)
                records = read_task_runs(root=root, metrics_dir=metrics_dir)
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["task"], "cli:params check")
                self.assertEqual(records[0]["status"], "ok")
                self.assertEqual(records[0]["exit_code"], 0)
                self.assertGreaterEqual(records[0]["duration_ms"], 0)
                self.assertGreaterEqual(records[0]["cpu_ms"], 0)

                code, output = _run_cli(
                    prefix + ["models", "rollback", "--dry-run"]
                )
                self.assertEqual(code, 2)
                records = read_task_runs(root=root, metrics_dir=metrics_dir)
                self.assertEqual(len(records), 2)
                self.assertEqual(records[-1]["task"], "cli:models rollback")
                self.assertEqual(records[-1]["status"], "failed")
                self.assertEqual(records[-1]["exit_code"], 2)
                self.assertEqual(records[-1]["metadata"], {"dry_run": True})

                code, output = _run_cli(
                    prefix
                    + [
                        "metrics",
                        "show",
                        "--metrics-dir",
                        str(metrics_dir),
                        "--limit",
                        "5",
                    ]
                )
                self.assertEqual(code, 0, output)
                self.assertIn("MÉTRIQUES DES TÂCHES", output)
                self.assertIn("Source         :", output)
                self.assertIn("cli:params check", output)
                self.assertIn("cli:models rollback", output)
                self.assertIn("Taux échec : 50.00 %", output)
                self.assertIn("Derniers enregistrements", output)
                # La commande metrics show ne s'auto-enregistre pas.
                self.assertEqual(
                    len(read_task_runs(root=root, metrics_dir=metrics_dir)),
                    2,
                )

                code, output = _run_cli(
                    [
                        "--params",
                        str(params),
                        "metrics",
                        "show",
                        "--metrics-dir",
                        str(root / "absent"),
                        "--limit",
                        "0",
                    ]
                )
                self.assertEqual(code, 0, output)
                self.assertIn("Aucune tâche enregistrée", output)
                self.assertNotIn("Derniers enregistrements", output)


@unittest.skipUnless(
    HAS_BACKEND and HAS_PIL, "dépendances backend de prédiction absentes"
)
class BackendObservabilityServiceTests(unittest.TestCase):
    def test_record_prediction_metric_and_failure_isolation(self) -> None:
        assert services is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metrics_dir = root / "metrics"
            record = services.record_prediction_metric(
                "ok",
                duration_ms=12.345,
                cpu_ms=6.789,
                metadata={"images_count": 1, "detections_count": 2},
                root=root,
                metrics_dir=metrics_dir,
            )
            self.assertIsNotNone(record)
            assert record is not None
            self.assertEqual(record["task"], "prediction.upload")
            self.assertEqual(record["status"], "ok")
            stored = read_task_runs(root=root, metrics_dir=metrics_dir)
            self.assertEqual(len(stored), 1)
            self.assertEqual(stored[0]["metadata"]["detections_count"], 2)

            # Un emplacement de métriques invalide ne fait jamais échouer l'appel.
            blocked = root / "blocked"
            blocked.write_text("file", encoding="utf-8")
            result = services.record_prediction_metric(
                "failed",
                duration_ms=1,
                error="bad_request",
                exit_code=1,
                root=root,
                metrics_dir=blocked / "sub",
            )
            self.assertIsNone(result)

    def test_get_observability_metrics_aggregates_history_and_tasks(self) -> None:
        assert services is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_backend_workspace(root)
            history_dir = root / "storage" / "api_predictions"
            metrics_dir = root / "storage" / "observability"
            _write_history_record(
                history_dir,
                analysis_id="20260101T100000Z-aaaaaaaa",
                created_at="2026-01-01T10:00:00Z",
                images_count=2,
                detections_count=2,
                mean_confidence=0.5,
                class_counts={"crack": 2},
                model={"name": "best.pt", "source": "params", "version": None},
            )
            _write_history_record(
                history_dir,
                analysis_id="20260101T100100Z-bbbbbbbb",
                created_at="2026-01-01T10:01:00Z",
                images_count=1,
                detections_count=1,
                mean_confidence=0.2,
                class_counts={"dent": 1},
                model={
                    "name": "baseline-2",
                    "source": "registry",
                    "version": "v1",
                },
            )
            record_task_run(
                "prediction.upload",
                "ok",
                duration_ms=100,
                cpu_ms=50,
                metadata={"images_count": 1},
                root=root,
                metrics_dir=metrics_dir,
                recorded_at="2026-01-01T10:00:00Z",
            )
            record_task_run(
                "prediction.upload",
                "failed",
                duration_ms=10,
                error="invalid_file",
                exit_code=1,
                root=root,
                metrics_dir=metrics_dir,
                recorded_at="2026-01-01T10:02:00Z",
            )
            with mock.patch.dict(
                os.environ,
                {
                    "MODEL_REGISTRY_DIR": "",
                    "PREDICTION_HISTORY_DIR": "",
                    "TASK_METRICS_DIR": "",
                },
            ):
                payload = services.get_observability_metrics(
                    root=root,
                    history_dir=history_dir,
                    metrics_dir=metrics_dir,
                )

            self.assertEqual(payload["model"]["source"], "params")
            self.assertIsNone(payload["model"]["version"])
            self.assertEqual(payload["deployment"], None)
            predictions = payload["predictions"]
            self.assertEqual(predictions["analyses"], 2)
            self.assertEqual(predictions["images"], 3)
            self.assertEqual(predictions["detections"], 3)
            self.assertAlmostEqual(predictions["mean_confidence"], 0.4)
            self.assertEqual(
                predictions["class_counts"], {"crack": 2, "dent": 1}
            )
            self.assertEqual(
                predictions["model_versions"],
                {"params": 1, "registry:v1": 1},
            )
            self.assertEqual(
                predictions["latest_at"], "2026-01-01T10:01:00Z"
            )
            self.assertEqual(
                predictions["history_path"], "storage/api_predictions"
            )

            tasks = payload["tasks"]
            self.assertEqual(tasks["total"], 2)
            self.assertEqual(tasks["status_counts"]["ok"], 1)
            self.assertEqual(tasks["status_counts"]["failed"], 1)
            self.assertEqual(tasks["success_rate"], 0.5)
            self.assertEqual(tasks["failure_rate"], 0.5)
            self.assertEqual(tasks["tasks"]["prediction.upload"]["runs"], 2)
            self.assertEqual(payload["task_metrics"]["records"], 2)
            self.assertEqual(
                payload["task_metrics"]["path"],
                "storage/observability/task_runs.jsonl",
            )
            self.assertEqual(payload["warnings"], [])
            self.assertTrue(payload["generated_at"])

            # Un fichier de métriques corrompu n'empêche pas la réponse.
            (metrics_dir / FILENAME).write_text(
                "{corrompu\n" + json.dumps({"bad": True}) + "\n",
                encoding="utf-8",
            )
            tolerant = services.get_observability_metrics(
                root=root,
                history_dir=history_dir,
                metrics_dir=metrics_dir,
            )
            self.assertEqual(tolerant["tasks"]["total"], 0)
            self.assertEqual(tolerant["task_metrics"]["records"], 0)


@unittest.skipUnless(
    HAS_BACKEND and HAS_PIL and HAS_DJANGO,
    "dépendances backend/Django/Pillow absentes",
)
class BackendObservabilityApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert django is not None
        os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
        django.setup()

    def test_metrics_endpoint_and_prediction_metrics(self) -> None:
        assert (
            services is not None
            and override_settings is not None
            and Client is not None
            and Image is not None
            and SimpleUploadedFile is not None
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_backend_workspace(root)
            history_dir = root / "storage" / "api_predictions"
            metrics_dir = root / "storage" / "observability"
            settings_override = override_settings(
                AEROSENSE_ROOT=str(root),
                PREDICTION_HISTORY_DIR=str(history_dir),
                MODEL_REGISTRY_DIR="",
                TASK_METRICS_DIR=str(metrics_dir),
                PREDICTION_MAX_FILES=4,
                PREDICTION_MAX_FILE_SIZE=1_000_000,
                PREDICTION_DEVICE="cpu",
                ALLOWED_HOSTS=["testserver", "localhost", "backend"],
            )
            buffer = io.BytesIO()
            Image.new("RGB", (32, 24), (10, 20, 30)).save(
                buffer, format="PNG"
            )
            png = buffer.getvalue()

            with settings_override:
                client = Client()
                response = client.get("/api/metrics/")
                self.assertEqual(response.status_code, 200)
                empty_payload = response.json()
                self.assertEqual(empty_payload["tasks"]["total"], 0)
                self.assertEqual(empty_payload["predictions"]["analyses"], 0)
                self.assertEqual(
                    empty_payload["task_metrics"]["path"],
                    "storage/observability/task_runs.jsonl",
                )

                method = client.post("/api/metrics/", data={})
                self.assertEqual(method.status_code, 405)
                self.assertEqual(
                    method.json()["error"]["code"], "method_not_allowed"
                )

                with mock.patch.object(
                    services, "predict_single_image", return_value=[]
                ):
                    upload = SimpleUploadedFile(
                        "photo.png", png, content_type="image/png"
                    )
                    created = client.post(
                        "/api/predictions/",
                        {"images": [upload], "conf": "0.25"},
                    )
                self.assertEqual(created.status_code, 201)
                record = created.json()
                self.assertEqual(record["model"]["source"], "params")

                bad = client.post(
                    "/api/predictions/",
                    {
                        "images": [
                            SimpleUploadedFile(
                                "note.txt",
                                b"pas une image",
                                content_type="text/plain",
                            )
                        ]
                    },
                )
                self.assertEqual(bad.status_code, 400)
                bad_code = bad.json()["error"]["code"]
                self.assertEqual(bad_code, "unsupported_file_type")

                wrong_type = client.post(
                    "/api/predictions/",
                    {
                        "images": [
                            SimpleUploadedFile(
                                "photo.png",
                                png,
                                content_type="text/plain",
                            )
                        ]
                    },
                )
                self.assertEqual(wrong_type.status_code, 415)
                wrong_code = wrong_type.json()["error"]["code"]
                self.assertEqual(wrong_code, "unsupported_media_type")

                stored = read_task_runs(root=root, metrics_dir=metrics_dir)
                self.assertEqual(len(stored), 3)
                self.assertEqual(stored[0]["task"], "prediction.upload")
                self.assertEqual(stored[0]["status"], "ok")
                self.assertEqual(stored[0]["metadata"]["images_count"], 1)
                self.assertEqual(
                    stored[0]["metadata"]["analysis_id"],
                    record["analysis_id"],
                )
                self.assertEqual(stored[0]["metadata"]["model_source"], "params")
                self.assertIsNone(stored[0]["metadata"]["model_version"])
                self.assertEqual(stored[1]["status"], "failed")
                self.assertEqual(stored[1]["error"], bad_code)
                self.assertEqual(stored[1]["metadata"]["status_code"], 400)
                self.assertEqual(stored[1]["metadata"]["images_received"], 1)
                self.assertNotIn("note.txt", json.dumps(stored[1]))
                self.assertEqual(stored[2]["status"], "failed")
                self.assertEqual(stored[2]["error"], wrong_code)
                self.assertEqual(stored[2]["metadata"]["status_code"], 415)
                self.assertNotIn("photo.png", json.dumps(stored[2]))

                response = client.get("/api/metrics/")
                self.assertEqual(response.status_code, 200)
                payload = response.json()
                self.assertEqual(payload["predictions"]["analyses"], 1)
                self.assertEqual(payload["predictions"]["images"], 1)
                self.assertEqual(payload["predictions"]["detections"], 0)
                self.assertIsNone(payload["predictions"]["mean_confidence"])
                self.assertEqual(
                    payload["predictions"]["model_versions"], {"params": 1}
                )
                self.assertEqual(payload["tasks"]["total"], 3)
                self.assertEqual(payload["tasks"]["status_counts"]["ok"], 1)
                self.assertEqual(payload["tasks"]["status_counts"]["failed"], 2)
                self.assertAlmostEqual(payload["tasks"]["success_rate"], 0.3333)
                self.assertAlmostEqual(payload["tasks"]["failure_rate"], 0.6667)
                self.assertEqual(payload["task_metrics"]["records"], 3)
                self.assertEqual(payload["warnings"], [])

    def test_prometheus_metrics_endpoint(self) -> None:
        assert (
            services is not None
            and override_settings is not None
            and Client is not None
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_backend_workspace(root)
            history_dir = root / "storage" / "api_predictions"
            metrics_dir = root / "storage" / "observability"
            _write_history_record(
                history_dir,
                analysis_id="20260101T100000Z-aaaaaaaa",
                created_at="2026-01-01T10:00:00Z",
                images_count=2,
                detections_count=2,
                mean_confidence=0.6,
                class_counts={"crack": 2},
                model={
                    "name": "best.pt",
                    "source": "params",
                    "version": None,
                },
            )
            record_task_run(
                "prediction.upload",
                "ok",
                duration_ms=120,
                cpu_ms=60,
                metadata={"images_count": 2, "detections_count": 2},
                root=root,
                metrics_dir=metrics_dir,
                recorded_at="2026-01-01T10:00:00Z",
            )
            settings_override = override_settings(
                AEROSENSE_ROOT=str(root),
                PREDICTION_HISTORY_DIR=str(history_dir),
                MODEL_REGISTRY_DIR="",
                TASK_METRICS_DIR=str(metrics_dir),
                PREDICTION_MAX_FILES=4,
                PREDICTION_MAX_FILE_SIZE=1_000_000,
                PREDICTION_DEVICE="cpu",
                ALLOWED_HOSTS=["testserver", "localhost", "backend"],
            )
            with settings_override:
                client = Client()
                response = client.get("/api/metrics/prometheus/")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    response["Content-Type"], PROMETHEUS_CONTENT_TYPE
                )
                body = response.content.decode("utf-8")
                self.assertIn("aerosense_tasks_records 1", body)
                self.assertIn("aerosense_predictions_analyses 1", body)
                self.assertIn("aerosense_predictions_images 2", body)
                self.assertIn("aerosense_predictions_detections 2", body)
                self.assertIn(
                    "aerosense_predictions_mean_confidence 0.6", body
                )
                self.assertIn(
                    'aerosense_prediction_class_detections{class="crack"} 2',
                    body,
                )
                self.assertIn(
                    'aerosense_model_active_info{file_name="best.pt",name="best.pt",source="params",version=""} 1',
                    body,
                )
                self.assertIn(
                    'aerosense_task_duration_milliseconds{stat="p95",task="prediction.upload"} 120',
                    body,
                )
                self.assertNotIn("20260101T100000Z-aaaaaaaa", body)
                method = client.post("/api/metrics/prometheus/", data={})
                self.assertEqual(method.status_code, 405)
                self.assertEqual(
                    method.json()["error"]["code"], "method_not_allowed"
                )


if __name__ == "__main__":
    unittest.main()
