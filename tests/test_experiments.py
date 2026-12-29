"""Tests du suivi d'expériences YOLO (JSON local + MLflow optionnel)."""

from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

import main as cli
from ml.prefect.mlflow_utils import tracker
from ml.prefect.mlflow_utils.tracker import (
    ExperimentError,
    collect_git_state,
    experiment_exit_code,
    format_experiment_list,
    format_experiment_record,
    load_experiment_records,
    log_experiment,
    mlflow_tracking_ok,
    read_yolo_run,
)
from ml.prefect.vision.params import load_params, validate_params

ROOT = Path(__file__).resolve().parents[1]


def _run_cli(arguments: list[str]) -> tuple[int, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        code = cli.main(arguments)
    return code, buffer.getvalue()


def _base_data() -> dict:
    return copy.deepcopy(dict(load_params(ROOT / "params.yaml").data))


def _write_params(
    path: Path,
    dataset: Path | None = None,
    manifest: Path | None = None,
    *,
    tracking_dir: Path | None = None,
    mlflow_uri: str | None = None,
) -> Path:
    data = _base_data()
    if dataset is not None:
        data["paths"]["dataset"] = str(dataset)
    if manifest is not None:
        data["paths"]["manifest"] = str(manifest)
    if tracking_dir is not None:
        data["experiments"]["tracking_dir"] = str(tracking_dir)
    data["experiments"]["mlflow_tracking_uri"] = mlflow_uri
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _make_yolo_run(
    root: Path,
    *,
    name: str = "yolo11n_test",
    data_yaml: Path | None = None,
) -> Path:
    run = root / name
    weights = run / "weights"
    weights.mkdir(parents=True, exist_ok=True)

    args = {
        "task": "detect",
        "mode": "train",
        "model": "yolo11n.pt",
        "data": str(data_yaml) if data_yaml else "data/dataset/data.yaml",
        "epochs": 2,
        "imgsz": 640,
        "batch": 8,
        "seed": 42,
        "device": "0",
        "workers": 0,
        "save_dir": str(run),
    }
    (run / "args.yaml").write_text(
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
    rows = [
        {
            "epoch": "1",
            "time": "10.5",
            "metrics/precision(B)": "0.40",
            "metrics/recall(B)": "0.30",
            "metrics/mAP50(B)": "0.25",
            "metrics/mAP50-95(B)": "0.12",
        },
        {
            "epoch": "2",
            "time": "20.0",
            "metrics/precision(B)": "0.45",
            "metrics/recall(B)": "0.35",
            "metrics/mAP50(B)": "0.20",
            "metrics/mAP50-95(B)": "0.10",
        },
    ]
    with (run / "results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    (weights / "best.pt").write_bytes(b"poids-best-test")
    (weights / "last.pt").write_bytes(b"poids-last-test")
    (run / "results.png").write_bytes(b"png-test")
    return run


def _dataset(root: Path) -> tuple[Path, Path]:
    dataset = root / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    (dataset / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: valid/images\ntest: test/images\n",
        encoding="utf-8",
    )
    manifest = root / "metadata" / "split_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("image,split\n", encoding="utf-8")
    return dataset, manifest


class FakeMlflowActiveRun:
    def __init__(self, run_id: str) -> None:
        self.info = type("Info", (), {"run_id": run_id})()

    def __enter__(self) -> "FakeMlflowActiveRun":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


class FakeMlflow:
    def __init__(
        self,
        *,
        run_id: str = "fake-mlflow-run",
        fail_on: str | None = None,
    ) -> None:
        self.run_id = run_id
        self.fail_on = fail_on
        self.calls: list[tuple[str, object]] = []
        self.tracking_uri: str | None = None
        self.experiments: list[str] = []
        self.start_calls: list[dict] = []
        self.params: dict | None = None
        self.metrics: dict | None = None
        self.tags: dict | None = None
        self.artifacts: list[tuple[str, str | None]] = []

    def _maybe_fail(self, name: str) -> None:
        if self.fail_on == name:
            raise RuntimeError(f"échec simulé dans {name}")

    def set_tracking_uri(self, uri: str) -> None:
        self._maybe_fail("set_tracking_uri")
        self.tracking_uri = uri
        self.calls.append(("set_tracking_uri", uri))

    def set_experiment(self, name: str) -> None:
        self._maybe_fail("set_experiment")
        self.experiments.append(name)
        self.calls.append(("set_experiment", name))

    def start_run(self, **kwargs: object) -> FakeMlflowActiveRun:
        self._maybe_fail("start_run")
        self.start_calls.append(dict(kwargs))
        self.calls.append(("start_run", kwargs))
        return FakeMlflowActiveRun(self.run_id)

    def log_params(self, params: dict) -> None:
        self._maybe_fail("log_params")
        self.params = dict(params)
        self.calls.append(("log_params", params))

    def log_metrics(self, metrics: dict) -> None:
        self._maybe_fail("log_metrics")
        self.metrics = dict(metrics)
        self.calls.append(("log_metrics", metrics))

    def set_tags(self, tags: dict) -> None:
        self._maybe_fail("set_tags")
        self.tags = dict(tags)
        self.calls.append(("set_tags", tags))

    def log_artifact(self, path: str, artifact_path: str | None = None) -> None:
        self._maybe_fail("log_artifact")
        self.artifacts.append((path, artifact_path))
        self.calls.append(("log_artifact", (path, artifact_path)))


class ExperimentsParamsTests(unittest.TestCase):
    def test_root_params_expose_experiments_defaults(self) -> None:
        params = load_params(ROOT / "params.yaml")
        self.assertEqual(
            params.path("experiments.tracking_dir"),
            (ROOT / "runs/vision/experiments").resolve(),
        )
        self.assertIsNone(params.value("experiments.mlflow_tracking_uri"))
        self.assertEqual(
            params.value("experiments.mlflow_experiment"),
            "aerosense-vision",
        )
        effective = params.effective_data()
        self.assertEqual(
            effective["experiments"]["tracking_dir"],
            params.path("experiments.tracking_dir").as_posix(),
        )

    def test_validate_params_rejects_bad_experiments(self) -> None:
        cases: list[tuple[str, dict]] = []

        data = _base_data()
        data["experiments"]["inconnu"] = 1
        cases.append(("clé inconnue", data))

        data = _base_data()
        del data["experiments"]["tracking_dir"]
        cases.append(("tracking_dir manquant", data))

        data = _base_data()
        data["experiments"]["tracking_dir"] = None
        cases.append(("tracking_dir null", data))

        data = _base_data()
        data["experiments"]["tracking_dir"] = ""
        cases.append(("tracking_dir vide", data))

        data = _base_data()
        data["experiments"]["mlflow_tracking_uri"] = ""
        cases.append(("uri vide", data))

        data = _base_data()
        data["experiments"]["mlflow_tracking_uri"] = 123
        cases.append(("uri non texte", data))

        data = _base_data()
        data["experiments"]["mlflow_experiment"] = "  "
        cases.append(("expérience vide", data))

        data = _base_data()
        del data["experiments"]
        cases.append(("section absente", data))

        for label, payload in cases:
            with self.subTest(label=label):
                self.assertTrue(validate_params(payload), label)


class TrackerTests(unittest.TestCase):
    def test_read_yolo_run_selects_best_and_final_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset, _ = _dataset(tmp_path)
            run = _make_yolo_run(
                tmp_path, data_yaml=dataset / "data.yaml"
            )

            parsed = read_yolo_run(run)

            self.assertEqual(parsed["name"], "yolo11n_test")
            self.assertEqual(parsed["epochs_completed"], 2)
            self.assertEqual(parsed["duration_seconds"], 20.0)
            self.assertEqual(parsed["best"]["epoch"], 1)
            self.assertAlmostEqual(parsed["best"]["map50_95"], 0.12)
            self.assertEqual(parsed["final"]["epoch"], 2)
            self.assertAlmostEqual(parsed["final"]["precision"], 0.45)
            self.assertEqual(parsed["args"]["epochs"], 2)

    def test_read_yolo_run_errors_on_missing_or_invalid_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with self.assertRaises(ExperimentError):
                read_yolo_run(tmp_path / "absent")

            run = tmp_path / "run"
            run.mkdir()
            (run / "args.yaml").write_text("- pas\n- mapping\n", encoding="utf-8")
            (run / "results.csv").write_text(
                "epoch,time\n1,1.0\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ExperimentError, "mapping"):
                read_yolo_run(run)

            (run / "args.yaml").write_text("epochs: 2\n", encoding="utf-8")
            with self.assertRaisesRegex(ExperimentError, "métrique"):
                read_yolo_run(run)

            (run / "results.csv").write_text(
                "epoch,metrics/mAP50(B)\n1,0.2\n", encoding="utf-8"
            )
            parsed = read_yolo_run(run)
            self.assertIsNone(parsed["final"]["map50_95"])
            self.assertAlmostEqual(parsed["final"]["map50"], 0.2)

    def test_dataset_state_falls_back_to_params_when_run_path_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset, manifest = _dataset(tmp_path)
            params_path = _write_params(
                tmp_path / "config" / "params.yaml",
                dataset,
                manifest,
                tracking_dir=tmp_path / "tracking",
            )
            run = _make_yolo_run(tmp_path)
            args_path = run / "args.yaml"
            args = yaml.safe_load(args_path.read_text(encoding="utf-8"))
            args["data"] = r"C:\ancien\chemin\dataset\data.yaml"
            args_path.write_text(
                yaml.safe_dump(args, sort_keys=False), encoding="utf-8"
            )
            with mock.patch.dict(os.environ, {"MLFLOW_TRACKING_URI": ""}):
                record = log_experiment(
                    run,
                    params_path=params_path,
                    disable_mlflow=True,
                    repo_root=tmp_path,
                )
            state = record["dataset"]
            self.assertEqual(state["dataset"], "dataset")
            self.assertEqual(state["data_yaml"], "dataset/data.yaml")
            self.assertEqual(
                state["data_yaml_sha256"],
                hashlib.sha256((dataset / "data.yaml").read_bytes()).hexdigest(),
            )

    def test_experiment_logs_locally_and_to_fake_mlflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset, manifest = _dataset(tmp_path)
            params_path = _write_params(
                tmp_path / "config" / "params.yaml",
                dataset,
                manifest,
                tracking_dir=tmp_path / "tracking",
            )
            run = _make_yolo_run(
                tmp_path, data_yaml=dataset / "data.yaml"
            )
            fake = FakeMlflow(run_id="mlflow-123")

            with mock.patch.dict(os.environ, {"MLFLOW_TRACKING_URI": ""}):
                record = log_experiment(
                    run,
                    params_path=params_path,
                    mlflow_tracking_uri="http://localhost:5000",
                    mlflow_experiment="test-experiment",
                    mlflow_module=fake,
                    repo_root=tmp_path,
                    now="2026-01-01T00:00:00Z",
                )

            self.assertTrue(record["record_file"].endswith("yolo11n_test.json"))
            record_path = tmp_path / "tracking" / "yolo11n_test.json"
            self.assertTrue(record_path.is_file())
            saved = json.loads(record_path.read_text(encoding="utf-8"))
            self.assertEqual(saved, record)

            metrics = record["run"]["metrics"]
            self.assertEqual(metrics["best"]["epoch"], 1)
            self.assertEqual(metrics["best"]["map50_95"], 0.12)
            self.assertEqual(metrics["final"]["epoch"], 2)
            self.assertEqual(metrics["epochs_completed"], 2)
            self.assertEqual(metrics["duration_seconds"], 20.0)

            data_sha = hashlib.sha256(
                (dataset / "data.yaml").read_bytes()
            ).hexdigest()
            manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
            self.assertEqual(record["dataset"]["data_yaml_sha256"], data_sha)
            self.assertEqual(record["dataset"]["manifest_sha256"], manifest_sha)
            self.assertEqual(
                record["config"]["sha256"],
                load_params(params_path).sha256,
            )
            self.assertFalse(record["git"]["available"])
            self.assertIsNone(record["git"]["commit"])

            artifact_paths = {
                item["path"]: item for item in record["run"]["artifacts"]
            }
            self.assertIn("weights/best.pt", artifact_paths)
            self.assertEqual(
                artifact_paths["weights/best.pt"]["sha256"],
                hashlib.sha256(b"poids-best-test").hexdigest(),
            )
            self.assertEqual(
                artifact_paths["weights/best.pt"]["size_bytes"], 15
            )
            self.assertIn("results.csv", artifact_paths)

            self.assertEqual(record["mlflow"]["status"], "logged")
            self.assertEqual(record["mlflow"]["run_id"], "mlflow-123")
            self.assertEqual(fake.tracking_uri, "http://localhost:5000")
            self.assertEqual(fake.experiments, ["test-experiment"])
            self.assertEqual(fake.start_calls, [{"run_name": "yolo11n_test"}])
            self.assertEqual(fake.params["train_epochs"], 2)
            self.assertEqual(fake.params["train_seed"], 42)
            self.assertNotIn("train_save_dir", fake.params)
            self.assertAlmostEqual(fake.metrics["best_map50_95"], 0.12)
            self.assertAlmostEqual(fake.metrics["final_precision"], 0.45)
            self.assertAlmostEqual(fake.metrics["epochs_completed"], 2.0)
            self.assertEqual(fake.tags["params_sha256"], record["config"]["sha256"])
            self.assertEqual(fake.tags["data_yaml_sha256"], data_sha)
            self.assertEqual(fake.tags["manifest_sha256"], manifest_sha)
            self.assertEqual(fake.tags["yolo_run_name"], "yolo11n_test")
            logged_artifacts = {Path(path).name: folder for path, folder in fake.artifacts}
            self.assertEqual(logged_artifacts["best.pt"], "yolo_run/weights")
            self.assertEqual(logged_artifacts["args.yaml"], "yolo_run")
            self.assertEqual(logged_artifacts["results.csv"], "yolo_run")
            self.assertTrue(mlflow_tracking_ok(record))
            self.assertEqual(experiment_exit_code(record), 0)

            rendered = format_experiment_record(record)
            self.assertIn("EXPÉRIENCE YOLO", rendered)
            self.assertIn("Statut        : logged", rendered)
            self.assertIn("mlflow-123", rendered)

            # Re-journaliser le même run reprend le run MLflow existant.
            again = log_experiment(
                run,
                params_path=params_path,
                mlflow_tracking_uri="http://localhost:5000",
                mlflow_experiment="test-experiment",
                mlflow_module=fake,
                repo_root=tmp_path,
            )
            self.assertEqual(fake.start_calls[-1], {"run_id": "mlflow-123"})
            self.assertEqual(len(fake.experiments), 1)
            self.assertEqual(again["mlflow"]["run_id"], "mlflow-123")

    def test_local_only_and_unavailable_mlflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset, manifest = _dataset(tmp_path)
            params_path = _write_params(
                tmp_path / "params.yaml",
                dataset,
                manifest,
                tracking_dir=tmp_path / "tracking",
            )
            run = _make_yolo_run(
                tmp_path, data_yaml=dataset / "data.yaml"
            )

            with mock.patch.dict(os.environ, {"MLFLOW_TRACKING_URI": ""}):
                local = log_experiment(
                    run,
                    params_path=params_path,
                    repo_root=tmp_path,
                )
            self.assertEqual(local["mlflow"]["status"], "disabled")
            self.assertTrue(mlflow_tracking_ok(local))
            self.assertEqual(experiment_exit_code(local), 0)

            with mock.patch.object(
                tracker, "_import_mlflow", return_value=(None, "paquet absent")
            ), mock.patch.dict(os.environ, {"MLFLOW_TRACKING_URI": ""}):
                unavailable = log_experiment(
                    run,
                    params_path=params_path,
                    mlflow_tracking_uri="http://localhost:5000",
                    repo_root=tmp_path,
                )
            self.assertEqual(unavailable["mlflow"]["status"], "unavailable")
            self.assertEqual(unavailable["mlflow"]["error"], "paquet absent")
            self.assertFalse(mlflow_tracking_ok(unavailable))
            self.assertEqual(experiment_exit_code(unavailable), 1)
            self.assertTrue(unavailable["mlflow"]["error"])
            saved = json.loads(
                (tmp_path / "tracking" / "yolo11n_test.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(saved["mlflow"]["status"], unavailable["mlflow"]["status"])

    def test_mlflow_unavailable_and_failure_are_tracked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset, manifest = _dataset(tmp_path)
            params_path = _write_params(
                tmp_path / "params.yaml",
                dataset,
                manifest,
                tracking_dir=tmp_path / "tracking",
            )
            run = _make_yolo_run(
                tmp_path, data_yaml=dataset / "data.yaml"
            )

            with mock.patch.object(
                tracker, "_import_mlflow", return_value=(None, "absent")
            ):
                missing = log_experiment(
                    run,
                    params_path=params_path,
                    mlflow_tracking_uri="http://localhost:5000",
                    repo_root=tmp_path,
                )
            self.assertEqual(missing["mlflow"]["status"], "unavailable")
            self.assertIn("absent", missing["mlflow"]["error"])
            self.assertEqual(experiment_exit_code(missing), 1)
            self.assertTrue((tmp_path / "tracking" / "yolo11n_test.json").is_file())

            fake = FakeMlflow(fail_on="log_metrics")
            with self.assertLogs(tracker.LOGGER, level="WARNING"):
                failed = log_experiment(
                    run,
                    params_path=params_path,
                    mlflow_tracking_uri="http://localhost:5000",
                    mlflow_module=fake,
                    repo_root=tmp_path,
                )
            self.assertEqual(failed["mlflow"]["status"], "failed")
            self.assertIn("échec simulé", failed["mlflow"]["error"])
            self.assertEqual(experiment_exit_code(failed), 1)

    def test_mlflow_uri_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset, manifest = _dataset(tmp_path)
            run = _make_yolo_run(
                tmp_path, data_yaml=dataset / "data.yaml"
            )

            def uri_with(
                *,
                params_uri: str | None,
                cli_uri: str | None,
                env_uri: str,
                disable: bool = False,
            ) -> tuple[str | None, str]:
                tracking = tmp_path / f"tracking_{abs(hash((params_uri, cli_uri, env_uri, disable)))}"
                params_path = _write_params(
                    tmp_path / "params.yaml",
                    dataset,
                    manifest,
                    tracking_dir=tracking,
                    mlflow_uri=params_uri,
                )
                fake = FakeMlflow()
                with mock.patch.dict(
                    os.environ, {"MLFLOW_TRACKING_URI": env_uri}
                ), mock.patch.object(
                    tracker, "_import_mlflow", return_value=(fake, None)
                ):
                    record = log_experiment(
                        run,
                        params_path=params_path,
                        tracking_dir=tracking,
                        mlflow_tracking_uri=cli_uri,
                        disable_mlflow=disable,
                        repo_root=tmp_path,
                    )
                return fake.tracking_uri, record["mlflow"]["status"]

            self.assertEqual(
                uri_with(
                    params_uri=None,
                    cli_uri=None,
                    env_uri="http://env:5000",
                ),
                ("http://env:5000", "logged"),
            )
            self.assertEqual(
                uri_with(
                    params_uri="http://params:5000",
                    cli_uri=None,
                    env_uri="http://env:5000",
                ),
                ("http://params:5000", "logged"),
            )
            self.assertEqual(
                uri_with(
                    params_uri="http://params:5000",
                    cli_uri="http://cli:5000",
                    env_uri="http://env:5000",
                ),
                ("http://cli:5000", "logged"),
            )
            self.assertEqual(
                uri_with(
                    params_uri="http://params:5000",
                    cli_uri=None,
                    env_uri="http://env:5000",
                    disable=True,
                ),
                (None, "disabled"),
            )

    def test_same_run_name_in_other_directory_does_not_overwrite_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset, manifest = _dataset(tmp_path)
            params_path = _write_params(
                tmp_path / "params.yaml",
                dataset,
                manifest,
                tracking_dir=tmp_path / "tracking",
            )
            first = _make_yolo_run(
                tmp_path / "project_a",
                name="same_run",
                data_yaml=dataset / "data.yaml",
            )
            second = _make_yolo_run(
                tmp_path / "project_b",
                name="same_run",
                data_yaml=dataset / "data.yaml",
            )
            record_a = log_experiment(
                first,
                params_path=params_path,
                disable_mlflow=True,
                repo_root=tmp_path,
            )
            record_b = log_experiment(
                second,
                params_path=params_path,
                disable_mlflow=True,
                repo_root=tmp_path,
            )
            self.assertNotEqual(
                record_a["record_file"], record_b["record_file"]
            )
            records = load_experiment_records(tmp_path / "tracking")
            self.assertEqual(len(records), 2)

    def test_load_records_rejects_corrupted_json_and_collect_git_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tracking = tmp_path / "tracking"
            tracking.mkdir()
            (tracking / "broken.json").write_text("{", encoding="utf-8")
            with self.assertRaises(ExperimentError):
                load_experiment_records(tracking)

        state = collect_git_state(ROOT)
        self.assertEqual(
            set(state),
            {"available", "commit", "branch", "dirty", "changed_files"},
        )
        if state["available"]:
            self.assertRegex(str(state["commit"]), r"^[0-9a-f]{40}$")
            self.assertIsInstance(state["dirty"], bool)

    def test_cli_log_list_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset, manifest = _dataset(tmp_path)
            tracking = tmp_path / "tracking"
            params_path = _write_params(
                tmp_path / "params.yaml",
                dataset,
                manifest,
                tracking_dir=tracking,
            )
            run = _make_yolo_run(
                tmp_path, name="cli_run", data_yaml=dataset / "data.yaml"
            )

            code, output = _run_cli(
                [
                    "experiments",
                    "log",
                    "--params",
                    str(params_path),
                    "--run-dir",
                    str(run),
                    "--no-mlflow",
                ]
            )
            self.assertEqual(code, 0, output)
            self.assertIn("EXPÉRIENCE YOLO", output)
            self.assertIn("Statut        : disabled", output)
            self.assertTrue((tracking / "cli_run.json").is_file())

            code, output = _run_cli(
                [
                    "experiments",
                    "list",
                    "--params",
                    str(params_path),
                ]
            )
            self.assertEqual(code, 0, output)
            self.assertIn("cli_run", output)
            self.assertIn("Total : 1 expérience(s).", output)

            empty_dir = tmp_path / "empty_tracking"
            code, output = _run_cli(
                [
                    "experiments",
                    "list",
                    "--params",
                    str(params_path),
                    "--tracking-dir",
                    str(empty_dir),
                ]
            )
            self.assertEqual(code, 0, output)
            self.assertIn("Aucune expérience enregistrée", output)

            code, output = _run_cli(
                [
                    "experiments",
                    "log",
                    "--params",
                    str(params_path),
                    "--run-dir",
                    str(tmp_path / "absent_run"),
                ]
            )
            self.assertEqual(code, 2, output)
            self.assertIn("ERREUR", output)

            with mock.patch.object(
                tracker, "_import_mlflow", return_value=(None, "paquet absent")
            ):
                code, output = _run_cli(
                    [
                        "experiments",
                        "log",
                        "--params",
                        str(params_path),
                        "--run-dir",
                        str(run),
                        "--mlflow-uri",
                        "http://localhost:5000",
                    ]
                )
            self.assertEqual(code, 1, output)
            self.assertIn("AVERTISSEMENT", output)
            self.assertIn("unavailable", output)

            records = load_experiment_records(tracking)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["mlflow"]["status"], "unavailable")

            rendered = format_experiment_list(records, tracking_dir=tracking)
            self.assertIn("cli_run", rendered)
            self.assertIn("unavailable", rendered)


if __name__ == "__main__":
    unittest.main()
