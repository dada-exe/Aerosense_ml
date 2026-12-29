"""Tests de cohérence de la documentation (Phase 10)."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
EXPECTED_DOCS = (
    "README.md",
    "installation.md",
    "datasets_licences_protocole.md",
    "capteurs_donnees.md",
    "architecture.md",
    "scenario_demo.md",
    "rapport_scientifique.md",
)

_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
_MACHINE_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/](?:Users|Aerosense_ML|AEROSENSE_ML))|(?:/home/)|(?:/Users/)"
)


class DocumentationTests(unittest.TestCase):
    def test_expected_documents_exist_and_are_not_empty(self) -> None:
        for name in EXPECTED_DOCS:
            path = DOCS / name
            with self.subTest(document=name):
                self.assertTrue(path.is_file(), f"Document manquant : {name}")
                content = path.read_text(encoding="utf-8")
                self.assertGreater(len(content), 400, f"Document trop court : {name}")
                self.assertTrue(
                    content.lstrip().startswith("# "),
                    f"Le document {name} doit commencer par un titre de niveau 1",
                )

    def test_readme_links_to_phase10_documentation(self) -> None:
        readme = (ROOT / "ReadME").read_text(encoding="utf-8")
        for name in EXPECTED_DOCS:
            self.assertIn(f"docs/{name}", readme, f"Lien README manquant vers docs/{name}")

    def test_relative_markdown_links_resolve_to_existing_files(self) -> None:
        for name in EXPECTED_DOCS:
            path = DOCS / name
            content = path.read_text(encoding="utf-8")
            for raw_target in _LINK_RE.findall(content):
                target = raw_target.strip().split("#", 1)[0]
                if not target or target.startswith(("http://", "https://", "mailto:")):
                    continue
                with self.subTest(document=name, target=target):
                    resolved = (path.parent / target).resolve()
                    self.assertTrue(
                        resolved.exists(),
                        f"Lien relatif cassé dans docs/{name} : {target}",
                    )

    def test_no_machine_specific_absolute_paths_in_docs(self) -> None:
        for name in EXPECTED_DOCS:
            content = (DOCS / name).read_text(encoding="utf-8")
            with self.subTest(document=name):
                self.assertIsNone(
                    _MACHINE_PATH_RE.search(content),
                    f"Chemin absolu machine détecté dans docs/{name}",
                )

    def test_architecture_contains_mermaid_diagrams(self) -> None:
        content = (DOCS / "architecture.md").read_text(encoding="utf-8")
        blocks = re.findall(r"```mermaid\s+(.*?)```", content, flags=re.S)
        self.assertGreaterEqual(len(blocks), 3)
        joined = "\n".join(blocks)
        self.assertIn("flowchart", joined)
        self.assertIn("sequenceDiagram", joined)
        for node in (
            "Frontend",
            "Backend",
            "ML et orchestration",
            "Prometheus",
            "Grafana",
            "MLflow",
            "Prefect",
        ):
            self.assertIn(node, blocks[0])
        self.assertIn("/api/predictions/", joined)
        self.assertIn("storage/model_registry", content)

    def test_installation_covers_windows_docker_and_production(self) -> None:
        content = (DOCS / "installation.md").read_text(encoding="utf-8")
        for expected in (
            "Installation locale Windows",
            "Docker — développement",
            "Docker — production",
            "python main.py params check",
            "python main.py tests run-all",
            "docker compose up -d --build --wait",
            "docker-compose.prod.yml",
            "backend/config/settings_prod.py",
        ):
            self.assertIn(expected, content)

    def test_demo_scenario_cites_current_params_sha256(self) -> None:
        import hashlib

        expected = hashlib.sha256((ROOT / "params.yaml").read_bytes()).hexdigest()
        content = (DOCS / "scenario_demo.md").read_text(encoding="utf-8")
        self.assertIn(expected, content)

    def test_dataset_documentation_matches_params_defaults(self) -> None:
        params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
        content = (DOCS / "datasets_licences_protocole.md").read_text(encoding="utf-8")
        self.assertIn("CC BY 4.0", content)
        self.assertIn("3 173", content)
        self.assertIn("v3", content)
        ratios = params["split"]["ratios"]
        self.assertIn("0,70 / 0,15 / 0,15", content)
        self.assertAlmostEqual(ratios["train"], 0.70)
        self.assertIn(f"`seed={params['split']['seed']}`", content)
        evaluation = params["evaluation"]
        self.assertIn(f"`split: {evaluation['split']}`", content)
        self.assertIn(f"`conf: {evaluation['conf']}`", content)
        self.assertIn(f"`iou: {evaluation['iou']}`", content)

    def test_sensor_documentation_matches_params_defaults(self) -> None:
        params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
        content = (DOCS / "capteurs_donnees.md").read_text(encoding="utf-8")
        sensors = params["sensors"]
        ratios = sensors["split"]["ratios"]
        sequence = sensors["sequence"]
        for expected in (
            "python main.py sensors prepare",
            "python main.py sensors explore",
            "python main.py sensors baseline run --execute",
            "python main.py sensors sequence plan",
            "python main.py sensors sequence run --execute --no-mlflow",
            f"`seed={sensors['split']['seed']}`",
            f"<= {sensors['baseline']['early_fraction']}",
            f">= {1.0 - sensors['baseline']['late_fraction']}",
            f"`sequence_length: {sequence['sequence_length']}`",
            f"`stride: {sequence['stride']}`",
            f"`feature_clip: {sequence['feature_clip']}`",
            f"`grad_clip={sequence['grad_clip']}`",
            "RobustScaler",
            "CNN 1D",
            "GRU",
            "124 387",
            "9 358 652 744",
            "SHM_XB2.mat",
            "MLflow",
        ):
            self.assertIn(expected, content)
        self.assertIn(
            f"{ratios['train']} / {ratios['valid']} / {ratios['test']}",
            content.replace(",", "."),
        )
        self.assertIn("non document", content.lower())

    def test_sensor_sequence_documentation_matches_reports(self) -> None:
        reports = {
            "cnn1d": ROOT
            / "runs"
            / "sensors"
            / "sequence"
            / "ae_phase_cnn1d.json",
            "gru": ROOT / "runs" / "sensors" / "sequence" / "ae_phase_gru.json",
        }
        if not all(path.is_file() for path in reports.values()):
            self.skipTest("Rapports séquentiels locaux absents (runs/ ignoré par Git)")
        content = (DOCS / "capteurs_donnees.md").read_text(encoding="utf-8")
        import hashlib

        for architecture, path in reports.items():
            report = json.loads(path.read_text(encoding="utf-8"))
            with self.subTest(architecture=architecture):
                self.assertEqual(report["model"]["architecture"], architecture)
                self.assertIn(
                    hashlib.sha256(path.read_bytes()).hexdigest(), content
                )
                test_metrics = report["metrics"]["test"]
                for key in ("accuracy", "balanced_accuracy", "f1_late", "roc_auc"):
                    formatted = f"{test_metrics[key]:.4f}".replace(".", ",")
                    self.assertIn(formatted, content)
                self.assertEqual(
                    report["dataset"]["sequences_selected"], 6098
                )
                self.assertIn("6 098 séquences", content)

    def test_scientific_report_numbers_match_evaluation_artifact(self) -> None:
        report = (DOCS / "rapport_scientifique.md").read_text(encoding="utf-8")
        self.assertIn("0,2236", report)
        self.assertIn("0,0681", report)
        self.assertIn("0,0269", report)
        self.assertIn(
            "788a9b6e490d92dfe7465eb6cf170b396b3038d2e209bb0bd9ee0a9b1055d3f7",
            report,
        )
        evaluation_path = ROOT / "runs" / "vision" / "evaluation" / "yolo11n_baseline-2.json"
        if not evaluation_path.is_file():
            self.skipTest("Artefact d'évaluation local absent (runs/ ignoré par Git)")
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        self.assertEqual(
            evaluation["model"]["sha256"],
            "788a9b6e490d92dfe7465eb6cf170b396b3038d2e209bb0bd9ee0a9b1055d3f7",
        )
        self.assertEqual(evaluation["config"]["split"], "test")
        expectations = {
            "precision": "metrics/precision(B)",
            "recall": "metrics/recall(B)",
            "mAP50": "metrics/mAP50(B)",
            "mAP50-95": "metrics/mAP50-95(B)",
        }
        for label, key in expectations.items():
            value = evaluation["metrics"][key]
            formatted = f"{value:.4f}".replace(".", ",")
            with self.subTest(metric=label):
                self.assertIn(formatted, report)

    def test_demo_scenario_lists_expected_pages_and_checks(self) -> None:
        content = (DOCS / "scenario_demo.md").read_text(encoding="utf-8")
        for expected in (
            "Vue d'ensemble",
            "Jeu de données",
            "Expériences",
            "Nouvelle prédiction",
            "Rapports d'inférence",
            "/api/predictions/",
            "/api/models/",
            "storage/demo_registry",
            "docker compose down",
        ):
            self.assertIn(expected, content)


if __name__ == "__main__":
    unittest.main()
