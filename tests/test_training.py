"""Tests de l'entraînement YOLO paramétré, de la reprise et de la CLI."""

from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml

import main as cli
from ml.prefect.mlflow_utils import tracker
from ml.prefect.vision.params import load_params
from ml.prefect.vision.training import (
    TrainingError,
    build_train_kwargs,
    execute_training,
    format_training_plan,
    next_run_directory,
    plan_training,
    training_config_from_params,
    validate_training_config,
)

ROOT = Path(__file__).resolve().parents[1]


def _run_cli(arguments: list[str]) -> tuple[int, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        code = cli.main(arguments)
    return code, buffer.getvalue()


def _base_data() -> dict:
    return copy.deepcopy(dict(load_params(ROOT / "params.yaml").data))


def _write_params(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _make_dataset_yaml(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "data.yaml"
    path.write_text(
        "path: .\ntrain: train/images\nval: valid/images\ntest: test/images\n",
        encoding="utf-8",
    )
    return path


def _make_manifest(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "split_manifest.csv"
    path.write_text(
        "image,new_split,group_id\na.jpg,train,g1\n", encoding="utf-8"
    )
    return path


def _params_with_training(
    tmp_path: Path,
    *,
    resume: bool = False,
    resume_checkpoint: str | None = None,
) -> Path:
    dataset_yaml = _make_dataset_yaml(tmp_path / "dataset")
    manifest = _make_manifest(tmp_path / "metadata")
    data = _base_data()
    data["paths"]["manifest"] = str(manifest)
    data["training"].update(
        {
            "data": str(dataset_yaml),
            "project": str(tmp_path / "runs"),
            "name": "cli_train",
            "epochs": 2,
            "batch": 2,
            "imgsz": 64,
            "resume": resume,
            "resume_checkpoint": resume_checkpoint,
        }
    )
    data["experiments"]["tracking_dir"] = str(tmp_path / "tracking")
    data["experiments"]["mlflow_tracking_uri"] = None
    return _write_params(tmp_path / "params.yaml", data)


def _populate_run(run_dir: Path, data_yaml: Path | None = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "weights").mkdir(exist_ok=True)
    args = {
        "task": "detect",
        "mode": "train",
        "model": "yolo11n.pt",
        "data": str(data_yaml or "data/dataset/data.yaml"),
        "epochs": 2,
        "imgsz": 64,
        "batch": 2,
        "seed": 42,
        "device": "0",
        "save_dir": str(run_dir),
    }
    (run_dir / "args.yaml").write_text(
        yaml.safe_dump(args, sort_keys=False), encoding="utf-8"
    )
    columns = [
        "epoch",
        "time",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    ]
    row = {
        "epoch": "1",
        "time": "12.5",
        "metrics/precision(B)": "0.50",
        "metrics/recall(B)": "0.40",
        "metrics/mAP50(B)": "0.30",
        "metrics/mAP50-95(B)": "0.15",
    }
    with (run_dir / "results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerow(row)
    (run_dir / "weights" / "best.pt").write_bytes(b"best")
    (run_dir / "weights" / "last.pt").write_bytes(b"last")


class TrainingModuleTests(unittest.TestCase):
    def test_training_config_from_params_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path = _params_with_training(tmp_path)
            params = load_params(params_path)

            config = training_config_from_params(params)
            self.assertEqual(
                config.data_yaml,
                (tmp_path / "dataset" / "data.yaml").resolve(),
            )
            self.assertEqual(config.project, (tmp_path / "runs").resolve())
            self.assertEqual(config.name, "cli_train")
            self.assertEqual(config.epochs, 2)
            self.assertEqual(config.imgsz, 64)
            self.assertEqual(config.batch, 2)
            self.assertEqual(config.device, "0")
            self.assertEqual(config.seed, 42)
            self.assertEqual(config.optimizer, "auto")
            self.assertIs(config.resume, False)
            self.assertIsNone(config.resume_checkpoint)
            self.assertEqual(validate_training_config(config), [])

            overridden = training_config_from_params(
                params,
                overrides={
                    "epochs": 5,
                    "name": "autre",
                    "device": 0,
                    "resume": False,
                    "amp": False,
                    "plots": False,
                },
            )
            self.assertEqual(overridden.epochs, 5)
            self.assertEqual(overridden.name, "autre")
            self.assertEqual(overridden.device, 0)
            self.assertIs(overridden.amp, False)
            self.assertIs(overridden.plots, False)

            # Les chemins surchargés en CLI sont résolus depuis cwd.
            rel_dataset = tmp_path / "rel" / "data.yaml"
            rel_dataset.parent.mkdir()
            rel_dataset.write_text("path: .\n", encoding="utf-8")
            relative = training_config_from_params(
                params,
                overrides={
                    "data": "rel/data.yaml",
                    "project": "rel/runs",
                },
                cwd=tmp_path,
            )
            self.assertEqual(relative.data_yaml, rel_dataset.resolve())
            self.assertEqual(
                relative.project, (tmp_path / "rel" / "runs").resolve()
            )

            with self.assertRaisesRegex(
                TrainingError, "Configuration d'entraînement invalide"
            ):
                training_config_from_params(params, overrides={"epochs": 0})

    def test_validate_training_config_detects_invalid_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params = load_params(_params_with_training(tmp_path))
            base = training_config_from_params(params)
            self.assertEqual(validate_training_config(base), [])

            invalid_cases = {
                "data": replace(base, data_yaml="pas-un-chemin"),
                "project": replace(base, project=None),
                "modele vide": replace(base, model=""),
                "optimiseur vide": replace(base, optimizer="  "),
                "nom chemin": replace(base, name="a/b"),
                "device bool": replace(base, device=True),
                "device negatif": replace(base, device=-2),
                "epochs": replace(base, epochs=0),
                "imgsz": replace(base, imgsz=31),
                "batch": replace(base, batch=0),
                "workers": replace(base, workers=-1),
                "patience": replace(base, patience=-1),
                "save_period": replace(base, save_period=-2),
                "seed": replace(base, seed=True),
                "amp": replace(base, amp="oui"),
                "checkpoint sans resume": replace(
                    base, resume=False, resume_checkpoint=tmp_path / "last.pt"
                ),
            }
            for label, config in invalid_cases.items():
                with self.subTest(label=label):
                    self.assertTrue(validate_training_config(config), label)

    def test_plan_training_predicts_run_directory_and_exist_ok(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params = load_params(_params_with_training(tmp_path))
            project = (tmp_path / "runs").resolve()

            plan = plan_training(params)
            self.assertFalse(plan.resumed)
            self.assertEqual(plan.run_dir, project / "cli_train")
            self.assertIsNone(plan.resume_checkpoint)
            self.assertEqual(plan.warnings, ())
            self.assertIn("nouvel entraînement", format_training_plan(plan))
            self.assertFalse(plan.run_dir.exists())

            (project / "cli_train").mkdir(parents=True)
            second = plan_training(params)
            self.assertEqual(second.run_dir, project / "cli_train-2")
            (project / "cli_train-2").mkdir()
            third = plan_training(params)
            self.assertEqual(third.run_dir, project / "cli_train-3")

            exist_ok = plan_training(params, overrides={"exist_ok": True})
            self.assertEqual(exist_ok.run_dir, project / "cli_train")
            self.assertEqual(len(exist_ok.warnings), 1)
            self.assertIn(
                "exist_ok=true", format_training_plan(exist_ok)
            )

    def test_next_run_directory_handles_files_and_missing_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "runs"
            project.mkdir()
            self.assertEqual(next_run_directory(project, "exp"), project / "exp")
            (project / "exp").mkdir()
            self.assertEqual(
                next_run_directory(project, "exp"), project / "exp-2"
            )
            (project / "exp-2").write_text("fichier", encoding="utf-8")
            with self.assertRaisesRegex(TrainingError, "pas un dossier"):
                next_run_directory(project, "exp")

            params = load_params(_params_with_training(tmp_path))
            (tmp_path / "dataset" / "data.yaml").unlink()
            with self.assertRaisesRegex(TrainingError, "data.yaml introuvable"):
                plan_training(params)

    def test_resume_planning_default_and_explicit_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params = load_params(
                _params_with_training(tmp_path, resume=True)
            )
            default_checkpoint = (
                tmp_path / "runs" / "cli_train" / "weights" / "last.pt"
            )
            with self.assertRaisesRegex(
                TrainingError, "Checkpoint de reprise introuvable"
            ):
                plan_training(params)

            default_checkpoint.parent.mkdir(parents=True)
            default_checkpoint.write_bytes(b"last")
            plan = plan_training(params)
            self.assertTrue(plan.resumed)
            self.assertEqual(plan.run_dir, default_checkpoint.parent.parent)
            self.assertEqual(plan.resume_checkpoint, default_checkpoint)
            rendered = format_training_plan(plan)
            self.assertIn("Mode           : reprise", rendered)
            self.assertIn(str(default_checkpoint), rendered)

            explicit = tmp_path / "custom" / "weights" / "last.pt"
            explicit.parent.mkdir(parents=True)
            explicit.write_bytes(b"last")
            explicit_plan = plan_training(
                params, overrides={"resume_checkpoint": explicit}
            )
            self.assertEqual(explicit_plan.resume_checkpoint, explicit)
            self.assertEqual(explicit_plan.run_dir, explicit.parent.parent)

            other = tmp_path / "elsewhere" / "checkpoint.pt"
            other.parent.mkdir()
            other.write_bytes(b"last")
            other_plan = plan_training(
                params, overrides={"resume_checkpoint": other}
            )
            self.assertEqual(other_plan.run_dir, other.parent)

            with self.assertRaisesRegex(
                TrainingError, "Configuration d'entraînement invalide"
            ):
                plan_training(
                    params,
                    overrides={"resume": False, "resume_checkpoint": explicit},
                )

    def test_build_train_kwargs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config = training_config_from_params(
                load_params(_params_with_training(tmp_path))
            )
            kwargs = build_train_kwargs(config)
            self.assertEqual(kwargs["data"], str(config.data_yaml))
            self.assertEqual(kwargs["epochs"], 2)
            self.assertEqual(kwargs["imgsz"], 64)
            self.assertEqual(kwargs["batch"], 2)
            self.assertEqual(kwargs["project"], str(config.project))
            self.assertEqual(kwargs["name"], "cli_train")
            self.assertIs(kwargs["pretrained"], True)
            self.assertIs(kwargs["plots"], True)
            self.assertEqual(kwargs["save_period"], 10)
            self.assertNotIn("resume", kwargs)
            self.assertNotIn("resume_checkpoint", kwargs)

    def test_execute_training_with_injected_trainer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params = load_params(_params_with_training(tmp_path))
            plan = plan_training(params)
            calls = []

            def trainer(target_plan):
                calls.append(target_plan)
                target_plan.run_dir.mkdir(parents=True)
                return None

            result = execute_training(plan, trainer=trainer)
            self.assertEqual(result, plan.run_dir.resolve())
            self.assertEqual(calls, [plan])

            custom = tmp_path / "custom_run"
            custom.mkdir()

            result = execute_training(plan, trainer=lambda _: custom)
            self.assertEqual(result, custom.resolve())

            with self.assertRaisesRegex(TrainingError, "échec simulé"):
                execute_training(
                    plan,
                    trainer=mock.Mock(side_effect=RuntimeError("échec simulé")),
                )

            with self.assertRaisesRegex(TrainingError, "doit retourner"):
                execute_training(plan, trainer=lambda _: 123)  # type: ignore[arg-type,return-value]

            (tmp_path / "dataset" / "data.yaml").unlink()
            with self.assertRaisesRegex(TrainingError, "data.yaml introuvable"):
                execute_training(plan, trainer=trainer)

    def test_execute_resume_checks_checkpoint_before_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params = load_params(
                _params_with_training(tmp_path, resume=True)
            )
            checkpoint = tmp_path / "runs" / "cli_train" / "weights" / "last.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"last")
            plan = plan_training(params)
            checkpoint.unlink()
            trainer = mock.Mock()
            with self.assertRaisesRegex(
                TrainingError, "Checkpoint de reprise introuvable"
            ):
                execute_training(plan, trainer=trainer)
            trainer.assert_not_called()

    def test_run_ultralytics_new_and_resume_with_fake_module(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params = load_params(_params_with_training(tmp_path))
            plan = plan_training(params)
            save_dir = tmp_path / "fake_save"
            save_dir.mkdir()
            calls: list[tuple[str, object]] = []

            class FakeYOLO:
                def __init__(self, model: str) -> None:
                    calls.append(("init", model))
                    self.trainer = SimpleNamespace(save_dir=save_dir)

                def train(self, **kwargs: object) -> None:
                    calls.append(("train", kwargs))

            fake_module = types.ModuleType("ultralytics")
            fake_module.YOLO = FakeYOLO  # type: ignore[attr-defined]
            with mock.patch.dict(sys.modules, {"ultralytics": fake_module}):
                result = execute_training(plan)
            self.assertEqual(result, save_dir.resolve())
            self.assertEqual(calls[0], ("init", "yolo11n.pt"))
            self.assertEqual(calls[1][0], "train")
            train_kwargs = calls[1][1]
            self.assertEqual(train_kwargs["epochs"], 2)
            self.assertEqual(train_kwargs["data"], str(plan.config.data_yaml))

            # Reprise : le checkpoint est passé à YOLO et resume=True.
            calls.clear()
            resume_params = load_params(
                _params_with_training(tmp_path, resume=True)
            )
            checkpoint = tmp_path / "runs" / "cli_train" / "weights" / "last.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"last")
            resume_plan = plan_training(resume_params)
            with mock.patch.dict(sys.modules, {"ultralytics": fake_module}):
                result = execute_training(resume_plan)
            self.assertEqual(result, save_dir.resolve())
            self.assertEqual(calls[0], ("init", str(checkpoint)))
            self.assertEqual(calls[1], ("train", {"resume": True}))


class TrainingCliTests(unittest.TestCase):
    def test_plan_and_run_without_execute_do_not_train(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path = _params_with_training(tmp_path)
            project = tmp_path / "runs"

            code, output = _run_cli(
                ["training", "plan", "--params", str(params_path)]
            )
            self.assertEqual(code, 0, output)
            self.assertIn("ENTRAÎNEMENT YOLO", output)
            self.assertIn("nouvel entraînement", output)
            self.assertIn(str((project / "cli_train").resolve()), output)
            self.assertFalse((project / "cli_train").exists())

            code, output = _run_cli(
                ["training", "run", "--params", str(params_path)]
            )
            self.assertEqual(code, 0, output)
            self.assertIn("Mode planification", output)
            self.assertIn("aucun entraînement lancé", output)
            self.assertFalse((project / "cli_train").exists())

            code, output = _run_cli(
                [
                    "training",
                    "run",
                    "--dry-run",
                    "--params",
                    str(params_path),
                ]
            )
            self.assertEqual(code, 0, output)
            self.assertIn("Mode planification", output)
            self.assertFalse((project / "cli_train").exists())

            code, output = _run_cli(
                [
                    "training",
                    "plan",
                    "--params",
                    str(params_path),
                    "--epochs",
                    "7",
                    "--name",
                    "override",
                ]
            )
            self.assertEqual(code, 0, output)
            self.assertIn("Époques        : 7", output)
            self.assertIn(str((project / "override").resolve()), output)
            self.assertFalse((project / "override").exists())

            code, output = _run_cli(
                [
                    "training",
                    "plan",
                    "--params",
                    str(params_path),
                    "--epochs",
                    "0",
                ]
            )
            self.assertEqual(code, 2, output)
            self.assertIn("ERREUR", output)

            code, output = _run_cli(
                [
                    "training",
                    "plan",
                    "--params",
                    str(params_path),
                    "--resume",
                ]
            )
            self.assertEqual(code, 2, output)
            self.assertIn("Checkpoint de reprise introuvable", output)

            code, output = _run_cli(
                [
                    "training",
                    "plan",
                    "--params",
                    str(params_path),
                    "--data",
                    str(tmp_path / "absent" / "data.yaml"),
                ]
            )
            self.assertEqual(code, 2, output)
            self.assertIn("data.yaml introuvable", output)

    def test_run_execute_trains_and_logs_experiment_locally(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path = _params_with_training(tmp_path)
            data_yaml = tmp_path / "dataset" / "data.yaml"
            calls = []

            def fake_execute(plan):
                calls.append(plan)
                _populate_run(plan.run_dir, data_yaml)
                return plan.run_dir

            with mock.patch(
                "ml.prefect.vision.training.execute_training",
                side_effect=fake_execute,
            ):
                code, output = _run_cli(
                    [
                        "training",
                        "run",
                        "--execute",
                        "--no-mlflow",
                        "--params",
                        str(params_path),
                    ]
                )
            self.assertEqual(code, 0, output)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].config.epochs, 2)
            self.assertIn("Entraînement terminé", output)
            self.assertIn("EXPÉRIENCE YOLO", output)
            self.assertIn("Statut        : disabled", output)

            record_path = tmp_path / "tracking" / "cli_train.json"
            self.assertTrue(record_path.is_file())
            record = json.loads(record_path.read_text(encoding="utf-8"))
            self.assertEqual(record["run"]["name"], "cli_train")
            self.assertEqual(record["run"]["metrics"]["best"]["map50_95"], 0.15)
            self.assertEqual(record["run"]["metrics"]["final"]["epoch"], 1)
            self.assertEqual(record["mlflow"]["status"], "disabled")
            self.assertTrue(
                record["dataset"]["data_yaml_sha256"],
            )

            # Surcharges CLI et dossier de suivi explicite.
            calls.clear()
            custom_tracking = tmp_path / "custom_tracking"
            with mock.patch(
                "ml.prefect.vision.training.execute_training",
                side_effect=fake_execute,
            ):
                code, output = _run_cli(
                    [
                        "training",
                        "run",
                        "--execute",
                        "--no-mlflow",
                        "--params",
                        str(params_path),
                        "--epochs",
                        "6",
                        "--name",
                        "custom_run",
                        "--tracking-dir",
                        str(custom_tracking),
                    ]
                )
            self.assertEqual(code, 0, output)
            self.assertEqual(calls[0].config.epochs, 6)
            self.assertEqual(calls[0].config.name, "custom_run")
            self.assertTrue((custom_tracking / "custom_run.json").is_file())
            self.assertIn("Époques        : 6", output)

    def test_run_execute_resume_and_mlflow_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            checkpoint = (
                tmp_path / "runs" / "cli_train" / "weights" / "last.pt"
            )
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"last")
            params_path = _params_with_training(tmp_path, resume=True)
            data_yaml = tmp_path / "dataset" / "data.yaml"
            calls = []

            def fake_execute(plan):
                calls.append(plan)
                _populate_run(plan.run_dir, data_yaml)
                return plan.run_dir

            with mock.patch.object(
                tracker, "_import_mlflow", return_value=(None, "paquet mlflow absent")
            ), mock.patch(
                "ml.prefect.vision.training.execute_training",
                side_effect=fake_execute,
            ):
                code, output = _run_cli(
                    [
                        "training",
                        "run",
                        "--execute",
                        "--params",
                        str(params_path),
                        "--mlflow-uri",
                        "http://localhost:5000",
                    ]
                )
            self.assertEqual(code, 1, output)
            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0].resumed)
            self.assertEqual(calls[0].resume_checkpoint, checkpoint)
            self.assertIn("Mode           : reprise", output)
            self.assertIn("AVERTISSEMENT", output)
            record_path = tmp_path / "tracking" / "cli_train.json"
            self.assertTrue(record_path.is_file())
            record = json.loads(record_path.read_text(encoding="utf-8"))
            self.assertEqual(record["mlflow"]["status"], "unavailable")
            self.assertIn("mlflow", (record["mlflow"]["error"] or "").lower())

    def test_run_execute_errors_on_training_or_logging_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path = _params_with_training(tmp_path)

            with mock.patch(
                "ml.prefect.vision.training.execute_training",
                side_effect=TrainingError("échec simulé"),
            ):
                code, output = _run_cli(
                    [
                        "training",
                        "run",
                        "--execute",
                        "--no-mlflow",
                        "--params",
                        str(params_path),
                    ]
                )
            self.assertEqual(code, 1, output)
            self.assertIn("échec simulé", output)
            self.assertFalse(
                (tmp_path / "tracking" / "cli_train.json").exists()
            )

            # Entraînement OK mais run inexploitable pour le suivi.
            def execute_without_results(plan):
                plan.run_dir.mkdir(parents=True, exist_ok=True)
                return plan.run_dir

            with mock.patch(
                "ml.prefect.vision.training.execute_training",
                side_effect=execute_without_results,
            ):
                code, output = _run_cli(
                    [
                        "training",
                        "run",
                        "--execute",
                        "--no-mlflow",
                        "--params",
                        str(params_path),
                    ]
                )
            self.assertEqual(code, 1, output)
            self.assertIn("Entraînement terminé", output)
            self.assertIn("AVERTISSEMENT", output)
            self.assertIn("args.yaml introuvable", output)
            self.assertFalse(
                (tmp_path / "tracking" / "cli_train.json").exists()
            )


if __name__ == "__main__":
    unittest.main()
