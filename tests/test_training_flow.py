"""Tests du flux orchestré d'entraînement YOLO (Prefect ou repli local)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ml.prefect.flows import vision_training_flow as flow_module
from ml.prefect.flows.vision_training_flow import (
    PREFECT_AVAILABLE,
    TrainingFlowError,
    format_training_report,
    run_training_workflow,
    vision_training_flow,
)
from ml.prefect.mlflow_utils import tracker
from ml.prefect.vision import training as training_module
from ml.prefect.vision.training import TrainingError
from tests.test_training import (
    _params_with_training,
    _populate_run,
    _run_cli,
)


class TrainingFlowTests(unittest.TestCase):
    def test_plan_only_skips_execute_and_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path = _params_with_training(tmp_path)
            with mock.patch.object(
                training_module, "execute_training"
            ) as execute_mock:
                report = run_training_workflow(params_path)

            execute_mock.assert_not_called()
            self.assertTrue(report["ok"])
            self.assertEqual(report["exit_code"], 0)
            self.assertFalse(report["execute"])
            self.assertEqual(
                report["orchestrator"],
                "prefect" if PREFECT_AVAILABLE else "local",
            )
            self.assertIsNone(report["failed_stage"])
            self.assertIsNone(report["record"])
            self.assertEqual(
                [stage["stage"] for stage in report["stages"]],
                ["plan-training", "execute-training", "log-experiment"],
            )
            self.assertEqual(
                [stage["status"] for stage in report["stages"]],
                ["ok", "skipped", "skipped"],
            )
            self.assertIn("ENTRAÎNEMENT YOLO", report["plan_text"])
            self.assertFalse((tmp_path / "runs" / "cli_train").exists())
            self.assertFalse(
                (tmp_path / "tracking" / "cli_train.json").exists()
            )

            rendered = format_training_report(report)
            self.assertIn("Orchestrateur :", rendered)
            self.assertIn("Mode planification : aucun entraînement lancé.", rendered)
            self.assertIn("--execute", rendered)

    def test_plan_error_returns_code_2_without_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path = _params_with_training(tmp_path)
            (tmp_path / "dataset" / "data.yaml").unlink()
            with mock.patch.object(
                training_module, "execute_training"
            ) as execute_mock:
                report = run_training_workflow(params_path, execute=True)
            execute_mock.assert_not_called()
            self.assertFalse(report["ok"])
            self.assertEqual(report["exit_code"], 2)
            self.assertEqual(report["failed_stage"], "plan-training")
            self.assertEqual(len(report["stages"]), 1)
            self.assertEqual(report["stages"][0]["status"], "error")
            rendered = format_training_report(report)
            self.assertIn("ERREUR", rendered)
            self.assertIn("data.yaml introuvable", rendered)
            self.assertNotIn("Mode planification", rendered)

    def test_execute_trains_and_logs_local_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path = _params_with_training(tmp_path)
            data_yaml = tmp_path / "dataset" / "data.yaml"
            calls = []

            def fake_execute(plan):
                calls.append(plan)
                _populate_run(plan.run_dir, data_yaml)
                return plan.run_dir

            with mock.patch.dict(os.environ, {"MLFLOW_TRACKING_URI": ""}), (
                mock.patch.object(
                    training_module, "execute_training", side_effect=fake_execute
                )
            ):
                report = run_training_workflow(
                    params_path, execute=True, disable_mlflow=True
                )

            self.assertEqual(len(calls), 1)
            self.assertTrue(report["ok"])
            self.assertEqual(report["exit_code"], 0)
            self.assertTrue(report["execute"])
            self.assertEqual(report["failed_stage"], None)
            self.assertEqual(
                [stage["status"] for stage in report["stages"]],
                ["ok", "ok", "ok"],
            )
            record = report["record"]
            self.assertIsInstance(record, dict)
            self.assertEqual(record["run"]["name"], "cli_train")
            self.assertEqual(record["mlflow"]["status"], "disabled")
            self.assertEqual(
                record["run"]["metrics"]["best"]["map50_95"], 0.15
            )
            record_path = tmp_path / "tracking" / "cli_train.json"
            self.assertTrue(record_path.is_file())
            self.assertEqual(
                json.loads(record_path.read_text(encoding="utf-8"))["run"]["name"],
                "cli_train",
            )

            rendered = format_training_report(report)
            self.assertIn("Entraînement terminé", rendered)
            self.assertIn("EXPÉRIENCE YOLO", rendered)
            self.assertIn("Statut        : disabled", rendered)

    def test_execute_failure_stops_before_logging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path = _params_with_training(tmp_path)
            with mock.patch.object(
                training_module,
                "execute_training",
                side_effect=TrainingError("échec simulé"),
            ):
                report = run_training_workflow(
                    params_path, execute=True, disable_mlflow=True
                )
            self.assertFalse(report["ok"])
            self.assertEqual(report["exit_code"], 1)
            self.assertEqual(report["failed_stage"], "execute-training")
            self.assertEqual(
                [stage["stage"] for stage in report["stages"]],
                ["plan-training", "execute-training"],
            )
            self.assertIsNone(report["record"])
            self.assertFalse(
                (tmp_path / "tracking" / "cli_train.json").exists()
            )
            rendered = format_training_report(report)
            self.assertIn("ERREUR", rendered)
            self.assertIn("échec simulé", rendered)

            with mock.patch.object(
                training_module,
                "execute_training",
                side_effect=TrainingError("échec simulé"),
            ):
                with self.assertRaises(TrainingFlowError) as context:
                    vision_training_flow(
                        str(params_path), execute=True, disable_mlflow=True
                    )
            self.assertEqual(
                context.exception.report["failed_stage"], "execute-training"
            )

    def test_mlflow_unavailable_keeps_local_record_and_fails_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path = _params_with_training(tmp_path)
            data_yaml = tmp_path / "dataset" / "data.yaml"

            def fake_execute(plan):
                _populate_run(plan.run_dir, data_yaml)
                return plan.run_dir

            with mock.patch.object(
                training_module, "execute_training", side_effect=fake_execute
            ), mock.patch.object(
                tracker, "_import_mlflow", return_value=(None, "paquet absent")
            ):
                report = run_training_workflow(
                    params_path,
                    execute=True,
                    mlflow_tracking_uri="http://localhost:5000",
                )

            self.assertFalse(report["ok"])
            self.assertEqual(report["exit_code"], 1)
            self.assertEqual(report["failed_stage"], "log-experiment")
            record = report["record"]
            self.assertIsInstance(record, dict)
            self.assertEqual(record["mlflow"]["status"], "unavailable")
            self.assertEqual(record["mlflow"]["error"], "paquet absent")
            self.assertTrue(
                (tmp_path / "tracking" / "cli_train.json").is_file()
            )
            log_stage = report["stages"][-1]
            self.assertEqual(log_stage["stage"], "log-experiment")
            self.assertEqual(log_stage["status"], "failed")

            rendered = format_training_report(report)
            self.assertIn("EXPÉRIENCE YOLO", rendered)
            self.assertIn("Statut        : unavailable", rendered)
            self.assertIn("AVERTISSEMENT", rendered)

            with mock.patch.object(
                training_module, "execute_training", side_effect=fake_execute
            ), mock.patch.object(
                tracker, "_import_mlflow", return_value=(None, "paquet absent")
            ):
                with self.assertRaises(TrainingFlowError):
                    vision_training_flow(
                        str(params_path),
                        execute=True,
                        mlflow_tracking_uri="http://localhost:5000",
                    )

    def test_logging_failure_reports_warning_without_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path = _params_with_training(tmp_path)

            def execute_without_results(plan):
                plan.run_dir.mkdir(parents=True, exist_ok=True)
                return plan.run_dir

            with mock.patch.object(
                training_module,
                "execute_training",
                side_effect=execute_without_results,
            ):
                report = run_training_workflow(
                    params_path, execute=True, disable_mlflow=True
                )

            self.assertFalse(report["ok"])
            self.assertEqual(report["exit_code"], 1)
            self.assertEqual(report["failed_stage"], "log-experiment")
            self.assertIsNone(report["record"])
            rendered = format_training_report(report)
            self.assertIn("Entraînement terminé", rendered)
            self.assertIn("AVERTISSEMENT", rendered)
            self.assertIn("args.yaml introuvable", rendered)

    def test_cli_training_run_uses_flow_on_plan_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path = _params_with_training(tmp_path)
            code, output = _run_cli(
                [
                    "training",
                    "run",
                    "--params",
                    str(params_path),
                    "--data",
                    str(tmp_path / "absent" / "data.yaml"),
                ]
            )
            self.assertEqual(code, 2, output)
            self.assertIn("ERREUR", output)
            self.assertIn("data.yaml introuvable", output)
            self.assertIn(
                "Orchestrateur : prefect" if PREFECT_AVAILABLE else "Orchestrateur : local",
                output,
            )
            self.assertIs(flow_module.PREFECT_AVAILABLE, PREFECT_AVAILABLE)


if __name__ == "__main__":
    unittest.main()
