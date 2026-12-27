"""Tests du flux Prefect (ou mode local) de préparation du pipeline vision."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

import yaml

import main as cli
from ml.prefect.flows.vision_preprocessing_flow import (
    PREFECT_AVAILABLE,
    STAGE_ORDER,
    VisionPipelineError,
    format_pipeline_report,
    vision_preprocessing_flow,
)
from ml.prefect.vision.params import load_params
from tests.helpers import create_yolo_dataset

ROOT = Path(__file__).resolve().parents[1]


def _run_cli(arguments: list[str]) -> tuple[int, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        code = cli.main(arguments)
    return code, buffer.getvalue()


def _write_params(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _build_params(
    tmp_path: Path,
    dataset: Path,
    *,
    build_dataset: dict | None = None,
) -> tuple[Path, dict[str, Path]]:
    run_dir = tmp_path / "run"
    paths = {
        "processed_vision": tmp_path / "processed" / "vision",
        "manifest": run_dir / "manifest.csv",
        "summary": run_dir / "manifest_summary.json",
        "corrections": run_dir / "corrections.csv",
        "anomaly_csv": run_dir / "anomalies.csv",
        "grouping_reports": run_dir / "grouping",
        "audit_reports": run_dir / "audit",
        "review_reports": run_dir / "review",
    }
    data = copy.deepcopy(dict(load_params(ROOT / "params.yaml").data))
    data["paths"].update(
        {
            "dataset": str(dataset),
            "processed_vision": str(paths["processed_vision"]),
            "manifest": str(paths["manifest"]),
            "summary": str(paths["summary"]),
            "physical_groups": None,
            "grouping_decisions": None,
            "near_duplicates": None,
            "annotation_corrections": str(paths["corrections"]),
            "anomaly_csv": str(paths["anomaly_csv"]),
            "grouping_reports": str(paths["grouping_reports"]),
            "audit_reports": str(paths["audit_reports"]),
            "review_reports": str(paths["review_reports"]),
        }
    )
    data["grouping"] = {
        "near_duplicate_max_distance": 4,
        "use_filename_heuristic": False,
    }
    data["split"] = {
        "ratios": {"train": 0.50, "valid": 0.25, "test": 0.25},
        "seed": 13,
        "restarts": 3,
        "max_iterations": 60,
    }
    data["build_dataset"] = build_dataset or {
        "version": None,
        "output": None,
    }
    params_path = _write_params(tmp_path / "config" / "params.yaml", data)
    paths["params"] = params_path
    return params_path, paths


def _synthetic_dataset(tmp_path: Path, *, invalid: bool = False) -> Path:
    return create_yolo_dataset(
        tmp_path / "dataset",
        {
            "train": [
                ("a.jpg", ["0 0.5 0.5 0.2 0.2"]),
                ("b.jpg", ["1 0.5 0.5 0.02 0.02", "0 0.7 0.7 0.1 0.1"]),
            ],
            "valid": [
                ("c.jpg", ["0 0.5 0.5 0.2 0.2"]),
                (
                    "d.jpg",
                    ["annotation invalide" if invalid else ""],
                ),
            ],
            "test": [
                ("e.jpg", ["1 0.5 0.5 0.2 0.2"]),
                ("f.jpg", ["0 0.5 0.5 0.2 0.2"]),
            ],
        },
    )


class VisionFlowTests(unittest.TestCase):
    def test_flow_runs_analysis_stages_and_skips_build_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = _synthetic_dataset(tmp_path)
            params_path, paths = _build_params(tmp_path, dataset)

            report = vision_preprocessing_flow(str(params_path))

            self.assertTrue(report["ok"])
            self.assertEqual(report["failed_stage"], None)
            self.assertEqual(report["exit_code"], 0)
            self.assertEqual(report["stage_order"], list(STAGE_ORDER))
            self.assertEqual(
                report["orchestrator"],
                "prefect" if PREFECT_AVAILABLE else "local",
            )
            stages = report["stages"]
            self.assertEqual(
                [stage["stage"] for stage in stages],
                list(STAGE_ORDER),
            )
            for stage in stages[:-1]:
                self.assertEqual(stage["status"], "ok", stage)
            self.assertEqual(stages[-1]["stage"], "build-dataset")
            self.assertEqual(stages[-1]["status"], "skipped")
            self.assertFalse(paths["processed_vision"].exists())

            self.assertTrue(paths["anomaly_csv"].is_file())
            for name in (
                "grouping_groups.csv",
                "grouping_conflicts.csv",
                "grouping_review.csv",
                "grouping_report.json",
            ):
                self.assertTrue((paths["grouping_reports"] / name).is_file())
            self.assertTrue(paths["manifest"].is_file())
            self.assertTrue(paths["summary"].is_file())
            for name in (
                "dataset_audit.json",
                "split_distributions.csv",
                "group_transitions.csv",
            ):
                self.assertTrue((paths["audit_reports"] / name).is_file())
            self.assertTrue(
                (paths["review_reports"] / "annotation_review_queue.csv").is_file()
            )
            self.assertTrue(
                (
                    paths["review_reports"]
                    / "annotation_review_summary.json"
                ).is_file()
            )
            self.assertTrue(paths["corrections"].is_file())

            summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
            self.assertEqual(summary["split_parameters"]["seed"], 13)
            self.assertEqual(summary["split_parameters"]["restarts"], 3)
            self.assertEqual(summary["split_parameters"]["max_iterations"], 60)
            self.assertEqual(
                summary["split_parameters"]["ratios"],
                {"train": 0.5, "valid": 0.25, "test": 0.25},
            )
            self.assertEqual(
                summary["grouping_parameters"]["near_duplicate_max_distance"],
                4,
            )
            self.assertIs(
                summary["grouping_parameters"]["use_filename_heuristic"],
                False,
            )

            rendered = format_pipeline_report(report)
            self.assertIn("Statut global : OK", rendered)
            self.assertIn("build-dataset", rendered)
            self.assertIn("Aucune cible configurée", rendered)

    def test_cli_pipeline_builds_only_explicit_target_and_never_overwrites(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = _synthetic_dataset(tmp_path)
            params_path, paths = _build_params(tmp_path, dataset)
            target = tmp_path / "targets" / "from_pipeline_v3"

            code, output = _run_cli(
                [
                    "pipeline",
                    "run",
                    "--params",
                    str(params_path),
                    "--output",
                    str(target),
                    "--dry-run",
                ]
            )
            self.assertEqual(code, 0, output)
            self.assertIn("Statut global : OK", output)
            self.assertFalse(target.exists())

            code, output = _run_cli(
                [
                    "pipeline",
                    "run",
                    "--params",
                    str(params_path),
                    "--output",
                    str(target),
                ]
            )
            self.assertEqual(code, 0, output)
            self.assertIn("Statut global : OK", output)
            self.assertTrue((target / "data.yaml").is_file())
            self.assertTrue((target / "dataset_provenance.json").is_file())

            # Une cible existante n'est jamais écrasée.
            code, output = _run_cli(
                [
                    "pipeline",
                    "run",
                    "--params",
                    str(params_path),
                    "--output",
                    str(target),
                ]
            )
            self.assertEqual(code, 1)
            self.assertIn("ECHEC (étape build-dataset)", output)
            self.assertTrue((target / "data.yaml").is_file())

            # Une version configurée dans params.yaml reste ignorée avec --skip-build.
            version_params, version_paths = _build_params(
                tmp_path / "versionned",
                dataset,
                build_dataset={"version": "v3", "output": None},
            )
            code, output = _run_cli(
                [
                    "pipeline",
                    "run",
                    "--params",
                    str(version_params),
                    "--skip-build",
                ]
            )
            self.assertEqual(code, 0, output)
            self.assertIn("Construction ignorée explicitement", output)
            self.assertFalse(
                (
                    version_paths["processed_vision"]
                    / "aircraft_damage_detection_v3"
                ).exists()
            )

    def test_pipeline_stops_on_validation_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = _synthetic_dataset(tmp_path, invalid=True)
            params_path, paths = _build_params(tmp_path, dataset)

            code, output = _run_cli(
                ["pipeline", "run", "--params", str(params_path)]
            )
            self.assertEqual(code, 1, output)
            self.assertIn(
                "ECHEC (étape validate-annotations)",
                output,
            )
            self.assertFalse(paths["anomaly_csv"].exists())
            self.assertFalse(paths["manifest"].exists())
            self.assertFalse(paths["grouping_reports"].exists())

            with self.assertRaises(VisionPipelineError) as raised:
                vision_preprocessing_flow(str(params_path))
            report = raised.exception.report
            self.assertFalse(report["ok"])
            self.assertEqual(report["failed_stage"], "validate-annotations")
            self.assertEqual(len(report["stages"]), 1)
            self.assertEqual(report["stages"][0]["status"], "failed")

    def test_missing_dataset_returns_configuration_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            missing_dataset = tmp_path / "dataset_absent"
            params_path, paths = _build_params(tmp_path, missing_dataset)

            code, output = _run_cli(
                ["pipeline", "run", "--params", str(params_path)]
            )
            self.assertEqual(code, 2, output)
            self.assertIn("ECHEC (étape validate-annotations)", output)
            self.assertFalse(paths["manifest"].exists())


if __name__ == "__main__":
    unittest.main()
