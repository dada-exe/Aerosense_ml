"""Tests de l'évaluation et de l'inférence YOLO (modules, CLI, rapports JSON)."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import yaml

import main as cli
from ml.prefect.vision.evaluation import (
    EvaluationError,
    build_eval_kwargs,
    evaluate_with_ultralytics,
    evaluation_config_from_params,
    execute_evaluation,
    format_evaluation_plan,
    format_evaluation_report,
    plan_evaluation,
    validate_evaluation_config,
)
from ml.prefect.vision.inference import (
    InferenceError,
    build_predict_kwargs,
    execute_inference,
    format_inference_plan,
    format_inference_report,
    plan_inference,
    predict_with_ultralytics,
    validate_inference_config,
)
from ml.prefect.vision.params import load_params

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


def _make_environment(tmp_path: Path) -> dict[str, Path]:
    dataset = tmp_path / "dataset"
    for split in ("train", "valid", "test"):
        (dataset / split / "images").mkdir(parents=True, exist_ok=True)
    data_yaml = dataset / "data.yaml"
    data_yaml.write_text(
        f"path: {dataset.as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "nc: 1\n"
        "names:\n"
        "  0: crack\n",
        encoding="utf-8",
    )
    model = tmp_path / "runs" / "model.pt"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"fake-weights")
    source = dataset / "test" / "images"
    (source / "img1.jpg").write_bytes(b"fake-image")
    return {
        "dataset": dataset,
        "data_yaml": data_yaml,
        "model": model,
        "source": source,
    }


def _params_for_env(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    env = _make_environment(tmp_path)
    data = _base_data()
    data["evaluation"].update(
        {
            "data": str(env["data_yaml"]),
            "model": str(env["model"]),
            "output_dir": str(tmp_path / "runs" / "evaluation"),
            "name": "run1",
            "split": "test",
            "imgsz": 64,
            "batch": 2,
            "workers": 0,
            "conf": 0.01,
            "iou": 0.5,
            "plots": False,
            "save_json": False,
            "exist_ok": False,
        }
    )
    data["inference"].update(
        {
            "model": str(env["model"]),
            "source": str(env["source"]),
            "project": str(tmp_path / "runs" / "predictions"),
            "name": "run1",
            "imgsz": 64,
            "conf": 0.25,
            "iou": 0.7,
            "max_det": 10,
            "save": True,
            "save_txt": False,
            "save_conf": True,
            "exist_ok": False,
        }
    )
    params_path = _write_params(tmp_path / "params.yaml", data)
    return params_path, env


class _Scalar:
    def __init__(self, value: float) -> None:
        self.value = value

    def item(self) -> float:
        return self.value


class EvaluationTests(unittest.TestCase):
    def test_plan_evaluation_does_not_write_and_exposes_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path, env = _params_for_env(tmp_path)
            params = load_params(params_path)

            plan = plan_evaluation(params)

            report_path = tmp_path / "runs" / "evaluation" / "run1.json"
            self.assertEqual(plan.report_path, report_path.resolve())
            self.assertEqual(
                plan.model_sha256,
                hashlib.sha256(env["model"].read_bytes()).hexdigest(),
            )
            self.assertFalse(report_path.exists())
            self.assertFalse((tmp_path / "runs" / "evaluation").exists())
            self.assertEqual(plan.config.split, "test")
            kwargs = build_eval_kwargs(plan.config)
            self.assertEqual(kwargs["data"], str(env["data_yaml"]))
            self.assertEqual(kwargs["split"], "test")
            self.assertFalse(kwargs["plots"])
            self.assertEqual(kwargs["project"], str((tmp_path / "runs" / "evaluation").resolve()))

            rendered = format_evaluation_plan(plan)
            self.assertIn("ÉVALUATION YOLO", rendered)
            self.assertIn("test", rendered)
            self.assertIn("planification seule", rendered)

            # Surcharges CLI résolues depuis le répertoire courant.
            overridden = plan_evaluation(
                params,
                overrides={
                    "split": "test",
                    "name": "override",
                    "model": "runs/model.pt",
                    "output_dir": "runs/eval_override",
                },
                cwd=tmp_path,
            )
            self.assertEqual(overridden.config.model, env["model"].resolve())
            self.assertEqual(
                overridden.report_path,
                (tmp_path / "runs" / "eval_override" / "override.json").resolve(),
            )

    def test_execute_evaluation_writes_report_and_versions_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path, env = _params_for_env(tmp_path)
            params = load_params(params_path)
            plan = plan_evaluation(params)
            calls: list[tuple[Path, dict]] = []

            def evaluator(model_path: Path, kwargs: dict) -> dict:
                calls.append((model_path, kwargs))
                return {
                    "metrics": {
                        "metrics/mAP50(B)": 0.5,
                        "metrics/mAP50-95(B)": _Scalar(0.25),
                    },
                    "speed": {"inference": 1.5},
                    "save_dir": str(tmp_path / "runs" / "evaluation" / "run1"),
                }

            report = execute_evaluation(plan, evaluator=evaluator)

            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], env["model"].resolve())
            self.assertTrue(plan.report_path.is_file())
            stored = json.loads(plan.report_path.read_text(encoding="utf-8"))
            self.assertEqual(stored["schema_version"], "1.0")
            self.assertEqual(stored["type"], "evaluation")
            self.assertEqual(stored["data"]["split"], "test")
            self.assertEqual(stored["data"]["sha256"], hashlib.sha256(env["data_yaml"].read_bytes()).hexdigest())
            self.assertEqual(stored["model"]["sha256"], plan.model_sha256)
            self.assertEqual(stored["metrics"]["metrics/mAP50(B)"], 0.5)
            self.assertEqual(stored["metrics"]["metrics/mAP50-95(B)"], 0.25)
            self.assertEqual(stored["speed"]["inference"], 1.5)
            self.assertEqual(report["report_file"], plan.report_path.as_posix())
            rendered = format_evaluation_report(report)
            self.assertIn("RAPPORT D'ÉVALUATION", rendered)
            self.assertIn("metrics/mAP50(B)", rendered)

            # Un second plan sans exist_ok ne réécrit pas le premier rapport.
            first_content = plan.report_path.read_text(encoding="utf-8")
            second_plan = plan_evaluation(params)
            self.assertEqual(second_plan.report_path.name, "run1-2.json")
            execute_evaluation(
                second_plan,
                evaluator=lambda *_: {"metrics": {"metrics/mAP50(B)": 0.6}},
            )
            self.assertEqual(
                plan.report_path.read_text(encoding="utf-8"), first_content
            )
            self.assertTrue(second_plan.report_path.is_file())

            # exist_ok réutilise explicitement le rapport existant.
            data = yaml.safe_load(params_path.read_text(encoding="utf-8"))
            data["evaluation"]["exist_ok"] = True
            params_exist = load_params(_write_params(tmp_path / "params_exist.yaml", data))
            reused = plan_evaluation(params_exist)
            self.assertEqual(reused.report_path.name, "run1.json")
            self.assertTrue(reused.warnings)
            self.assertIn("exist_ok=true", format_evaluation_plan(reused))

    def test_validation_and_plan_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path, env = _params_for_env(tmp_path)
            params = load_params(params_path)
            config = evaluation_config_from_params(params)

            self.assertEqual(validate_evaluation_config(config), [])
            self.assertTrue(validate_evaluation_config(replace(config, split="invalid")))
            self.assertTrue(validate_evaluation_config(replace(config, conf=-0.1)))
            self.assertTrue(validate_evaluation_config(replace(config, iou=0.0)))
            self.assertTrue(validate_evaluation_config(replace(config, name="../x")))
            self.assertTrue(validate_evaluation_config(replace(config, plots="oui")))
            self.assertTrue(validate_evaluation_config(replace(config, imgsz=8)))

            env["model"].unlink()
            with self.assertRaises(EvaluationError) as missing_model:
                plan_evaluation(params)
            self.assertIn("Modèle entraîné introuvable", str(missing_model.exception))

            params_path, env = _params_for_env(tmp_path / "other")
            params2 = load_params(params_path)
            for item in (env["dataset"] / "test" / "images").iterdir():
                item.unlink()
            (env["dataset"] / "test" / "images").rmdir()
            with self.assertRaises(EvaluationError) as missing_split:
                plan_evaluation(params2)
            self.assertIn("Dossier d'images du split 'test'", str(missing_split.exception))

            # data.yaml introuvable.
            with self.assertRaises(EvaluationError) as bad_data:
                plan_evaluation(
                    params2,
                    overrides={"data": str(env["dataset"] / "other.yaml")},
                )
            self.assertIn("data.yaml introuvable", str(bad_data.exception))

            env["data_yaml"].write_text(
                "path: .\nvalid: valid/images\n", encoding="utf-8"
            )
            with self.assertRaises(EvaluationError) as bad_yaml:
                plan_evaluation(params2)
            self.assertIn("Split 'test' introuvable", str(bad_yaml.exception))

    def test_execute_evaluation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path, env = _params_for_env(tmp_path)
            params = load_params(params_path)
            plan = plan_evaluation(params)

            with self.assertRaises(EvaluationError):
                execute_evaluation(plan, evaluator=lambda *_: ["pas", "un", "mapping"])
            with self.assertRaises(EvaluationError):
                execute_evaluation(
                    plan,
                    evaluator=lambda *_: (_ for _ in ()).throw(ValueError("boom")),
                )
            env["model"].unlink()
            with self.assertRaises(EvaluationError) as missing:
                execute_evaluation(plan, evaluator=lambda *_: {"metrics": {}})
            self.assertIn("Modèle entraîné introuvable", str(missing.exception))

            # CLI : erreur de plan -> code 2, plan seul -> code 0.
            params_path, env = _params_for_env(tmp_path / "cli")
            code, output = _run_cli(
                [
                    "--params",
                    str(params_path),
                    "evaluation",
                    "plan",
                    "--model",
                    str(tmp_path / "absent.pt"),
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("Modèle entraîné introuvable", output)
            self.assertTrue(callable(evaluate_with_ultralytics))

    def test_cli_evaluation_plan_dry_run_and_execute(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path, _ = _params_for_env(tmp_path)
            report_path = tmp_path / "runs" / "evaluation" / "run1.json"

            code, output = _run_cli(
                ["--params", str(params_path), "evaluation", "plan"]
            )
            self.assertEqual(code, 0, output)
            self.assertIn("ÉVALUATION YOLO", output)
            self.assertFalse(report_path.exists())

            code, output = _run_cli(
                ["--params", str(params_path), "evaluation", "run"]
            )
            self.assertEqual(code, 0, output)
            self.assertIn("Mode planification : aucune évaluation lancée.", output)
            self.assertFalse(report_path.exists())

            code, output = _run_cli(
                [
                    "--params",
                    str(params_path),
                    "evaluation",
                    "run",
                    "--dry-run",
                ]
            )
            self.assertEqual(code, 0, output)
            self.assertFalse(report_path.exists())

            with mock.patch(
                "ml.prefect.vision.evaluation.evaluate_with_ultralytics",
                return_value={
                    "metrics": {"metrics/mAP50(B)": 0.42},
                    "speed": {"inference": 2.0},
                    "save_dir": str(tmp_path / "val_out"),
                },
            ):
                code, output = _run_cli(
                    [
                        "--params",
                        str(params_path),
                        "evaluation",
                        "run",
                        "--execute",
                        "--name",
                        "cli_eval",
                    ]
                )
            self.assertEqual(code, 0, output)
            self.assertIn("RAPPORT D'ÉVALUATION", output)
            self.assertIn("metrics/mAP50(B)", output)
            cli_report = tmp_path / "runs" / "evaluation" / "cli_eval.json"
            self.assertTrue(cli_report.is_file())
            payload = json.loads(cli_report.read_text(encoding="utf-8"))
            self.assertEqual(payload["metrics"]["metrics/mAP50(B)"], 0.42)


class InferenceTests(unittest.TestCase):
    def test_plan_inference_does_not_write_and_handles_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path, env = _params_for_env(tmp_path)
            params = load_params(params_path)

            plan = plan_inference(params)

            output_dir = tmp_path / "runs" / "predictions" / "run1"
            self.assertEqual(plan.output_dir, output_dir.resolve())
            self.assertEqual(plan.report_path, (output_dir / "predictions.json").resolve())
            self.assertEqual(
                plan.model_sha256,
                hashlib.sha256(env["model"].read_bytes()).hexdigest(),
            )
            self.assertFalse(output_dir.exists())
            kwargs = build_predict_kwargs(plan.config)
            self.assertEqual(kwargs["source"], str(env["source"]))
            self.assertEqual(kwargs["conf"], 0.25)
            self.assertEqual(kwargs["max_det"], 10)
            self.assertTrue(kwargs["save"])

            rendered = format_inference_plan(plan)
            self.assertIn("INFÉRENCE YOLO", rendered)
            self.assertIn("planification seule", rendered)

            overridden = plan_inference(
                params,
                overrides={
                    "source": "dataset/test/images",
                    "model": "runs/model.pt",
                    "project": "runs/pred_override",
                    "name": "override",
                },
                cwd=tmp_path,
            )
            self.assertEqual(overridden.config.source, env["source"].resolve())
            self.assertEqual(
                overridden.output_dir,
                (tmp_path / "runs" / "pred_override" / "override").resolve(),
            )

    def test_execute_inference_writes_report_and_versions_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path, env = _params_for_env(tmp_path)
            params = load_params(params_path)
            plan = plan_inference(params)
            calls: list[tuple[Path, dict]] = []

            def predictor(model_path: Path, kwargs: dict) -> dict:
                calls.append((model_path, kwargs))
                return {
                    "predictions": [
                        {
                            "path": str(env["source"] / "img1.jpg"),
                            "image_size": [100, 100],
                            "detections": [
                                {
                                    "class_id": 0,
                                    "class_name": "crack",
                                    "confidence": 0.9,
                                    "bbox_xyxy": [1, 2, 30, 40],
                                }
                            ],
                        }
                    ],
                    "save_dir": str(plan.output_dir),
                }

            report = execute_inference(plan, predictor=predictor)

            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], env["model"].resolve())
            self.assertTrue(plan.report_path.is_file())
            stored = json.loads(plan.report_path.read_text(encoding="utf-8"))
            self.assertEqual(stored["type"], "inference")
            self.assertEqual(stored["count"], 1)
            self.assertEqual(stored["model"]["sha256"], plan.model_sha256)
            self.assertEqual(
                stored["predictions"][0]["detections"][0]["class_name"], "crack"
            )
            self.assertEqual(report["report_file"], plan.report_path.as_posix())
            rendered = format_inference_report(report)
            self.assertIn("RAPPORT D'INFÉRENCE", rendered)
            self.assertIn("1 détection(s)", rendered)

            first_content = plan.report_path.read_text(encoding="utf-8")
            second_plan = plan_inference(params)
            self.assertEqual(second_plan.output_dir.name, "run1-2")
            execute_inference(second_plan, predictor=lambda *_: [])
            self.assertEqual(
                plan.report_path.read_text(encoding="utf-8"), first_content
            )
            self.assertTrue(second_plan.report_path.is_file())
            self.assertEqual(
                json.loads(second_plan.report_path.read_text(encoding="utf-8"))["count"],
                0,
            )

            data = yaml.safe_load(params_path.read_text(encoding="utf-8"))
            data["inference"]["exist_ok"] = True
            params_exist = load_params(_write_params(tmp_path / "params_exist.yaml", data))
            reused = plan_inference(params_exist)
            self.assertEqual(reused.output_dir.name, "run1")
            self.assertTrue(reused.warnings)
            self.assertIn("exist_ok=true", format_inference_plan(reused))

    def test_inference_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path, env = _params_for_env(tmp_path)
            params = load_params(params_path)
            config = plan_inference(params).config
            from ml.prefect.vision.inference import inference_config_from_params

            self.assertEqual(inference_config_from_params(params), config)
            self.assertEqual(validate_inference_config(config), [])
            self.assertTrue(validate_inference_config(replace(config, conf=1.5)))
            self.assertTrue(validate_inference_config(replace(config, iou=0.0)))
            self.assertTrue(validate_inference_config(replace(config, max_det=0)))
            self.assertTrue(validate_inference_config(replace(config, name="../x")))
            self.assertTrue(validate_inference_config(replace(config, device="")))
            self.assertTrue(validate_inference_config(replace(config, save="oui")))

            for item in env["source"].iterdir():
                item.unlink()
            env["source"].rmdir()
            with self.assertRaises(InferenceError) as missing_source:
                plan_inference(params)
            self.assertIn("Source d'inférence introuvable", str(missing_source.exception))

            params_path2, env2 = _params_for_env(tmp_path / "other")
            params2 = load_params(params_path2)
            env2["model"].unlink()
            with self.assertRaises(InferenceError) as missing_model:
                plan_inference(params2)
            self.assertIn("Modèle entraîné introuvable", str(missing_model.exception))

    def test_execute_inference_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path, env = _params_for_env(tmp_path)
            params = load_params(params_path)
            plan = plan_inference(params)

            with self.assertRaises(InferenceError):
                execute_inference(plan, predictor=lambda *_: "pas-une-liste")
            with self.assertRaises(InferenceError):
                execute_inference(
                    plan,
                    predictor=lambda *_: (_ for _ in ()).throw(ValueError("boom")),
                )
            with self.assertRaises(InferenceError):
                execute_inference(plan, predictor=lambda *_: [123])
            for item in env["source"].iterdir():
                item.unlink()
            env["source"].rmdir()
            with self.assertRaises(InferenceError) as missing:
                execute_inference(plan, predictor=lambda *_: [])
            self.assertIn("Source d'inférence introuvable", str(missing.exception))
            self.assertTrue(callable(predict_with_ultralytics))

    def test_cli_inference_plan_dry_run_and_execute(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params_path, _ = _params_for_env(tmp_path)
            report_path = tmp_path / "runs" / "predictions" / "run1" / "predictions.json"

            code, output = _run_cli(
                ["--params", str(params_path), "inference", "plan"]
            )
            self.assertEqual(code, 0, output)
            self.assertIn("INFÉRENCE YOLO", output)
            self.assertFalse(report_path.exists())

            code, output = _run_cli(
                ["--params", str(params_path), "inference", "run"]
            )
            self.assertEqual(code, 0, output)
            self.assertIn("Mode planification : aucune inférence lancée.", output)
            self.assertFalse(report_path.exists())

            code, output = _run_cli(
                ["--params", str(params_path), "inference", "run", "--dry-run"]
            )
            self.assertEqual(code, 0, output)
            self.assertFalse(report_path.exists())

            with mock.patch(
                "ml.prefect.vision.inference.predict_with_ultralytics",
                return_value={
                    "predictions": [
                        {
                            "path": "img1.jpg",
                            "detections": [
                                {
                                    "class_id": 0,
                                    "class_name": "crack",
                                    "confidence": 0.8,
                                    "bbox_xyxy": [0, 0, 10, 10],
                                }
                            ],
                        }
                    ],
                    "save_dir": str(tmp_path / "pred_out"),
                },
            ):
                code, output = _run_cli(
                    [
                        "--params",
                        str(params_path),
                        "inference",
                        "run",
                        "--execute",
                        "--name",
                        "cli_pred",
                    ]
                )
            self.assertEqual(code, 0, output)
            self.assertIn("RAPPORT D'INFÉRENCE", output)
            self.assertIn("1 détection(s)", output)
            cli_report = tmp_path / "runs" / "predictions" / "cli_pred" / "predictions.json"
            self.assertTrue(cli_report.is_file())
            payload = json.loads(cli_report.read_text(encoding="utf-8"))
            self.assertEqual(payload["count"], 1)

            code, output = _run_cli(
                [
                    "--params",
                    str(params_path),
                    "inference",
                    "plan",
                    "--source",
                    str(tmp_path / "absent"),
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("Source d'inférence introuvable", output)


if __name__ == "__main__":
    unittest.main()
