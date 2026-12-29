"""Tests unitaires du lanceur central main.py (scripts, tests et pipeline)."""

from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import yaml

import main as cli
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


class MainCliTests(unittest.TestCase):
    def test_every_repository_script_is_registered_once(self) -> None:
        self.assertEqual(len(cli.SCRIPTS_BY_NAME), len(cli.SCRIPTS))
        by_path: dict[str, str] = {}

        for spec in cli.SCRIPTS:
            if spec.builtin is not None:
                self.assertIn(spec.builtin, cli.BUILTIN_SPECS)
                self.assertIsNone(spec.path)
                continue
            self.assertIsNotNone(spec.path)
            path = ROOT / str(spec.path)
            self.assertTrue(path.is_file(), f"Script manquant : {spec.path}")
            self.assertNotIn(
                spec.path,
                by_path,
                f"Script enregistré deux fois : {spec.path}",
            )
            by_path[str(spec.path)] = spec.name

        expected_discovered: set[str] = set()
        for directory in (
            ROOT / "aerosence_workspace",
            ROOT / "aerosence_workspace" / "scripts",
        ):
            for path in directory.glob("*.py"):
                expected_discovered.add(path.relative_to(ROOT).as_posix())
        for root_script in (
            "audit_yolo.py",
            "inspect_yolo_formats.py",
            "validate_yolo_annotations.py",
            "test_annotation_validator.py",
            "test_anomaly_detector.py",
            "ml/prefect/vision/train_yolo.py",
        ):
            expected_discovered.add(root_script)

        self.assertEqual(set(by_path), expected_discovered)

        self.assertEqual(
            {spec.builtin for spec in cli.SCRIPTS if spec.builtin},
            set(cli.BUILTIN_SPECS),
        )
        self.assertEqual(
            set(cli.BUILTIN_SPECS),
            {
                "validate-annotations",
                "detect-anomalies",
                "build-grouping",
                "build-split-manifest",
                "check-split-manifest",
                "audit-dataset",
                "review-annotations",
                "build-dataset",
            },
        )

        self.assertTrue(cli.SCRIPTS_BY_NAME["train-yolo"].heavy)
        self.assertTrue(cli.SCRIPTS_BY_NAME["train-yolo"].protected)
        for name in (
            "build-yolo-dataset",
            "prepare-aircraft-yolo",
            "prepare-grouped-split",
            "optimize-grouped-split",
        ):
            self.assertTrue(cli.SCRIPTS_BY_NAME[name].protected)
        for name in (
            "audit-perceptual-duplicates",
            "audit-repeated-aircraft-images",
            "verify-cross-split-duplicates",
        ):
            self.assertTrue(cli.SCRIPTS_BY_NAME[name].heavy)

    def test_scripts_list_and_run_all_dry_run_protect_heavy_and_protected(self) -> None:
        code, output = _run_cli(["scripts", "list"])
        self.assertEqual(code, 0)
        self.assertIn("build-split-manifest", output)
        self.assertIn("train-yolo", output)
        self.assertIn("protected", output)
        self.assertIn("heavy", output)

        code, output = _run_cli(["scripts", "run-all", "--dry-run"])
        self.assertEqual(code, 0)
        self.assertIn("Mode --dry-run : aucun script exécuté.", output)
        self.assertIn("[IGNORE:heavy,protected] train-yolo", output)
        self.assertIn("[IGNORE:protected] build-yolo-dataset", output)
        self.assertIn("[IGNORE:heavy] audit-perceptual-duplicates", output)
        self.assertIn("[A_EXECUTER] build-split-manifest", output)
        self.assertIn("[A_EXECUTER] audit-yolo", output)
        self.assertIn("[IGNORE:sans cible] build-dataset", output)
        self.assertNotIn("[A_EXECUTER] build-dataset", output)

        code, output = _run_cli(
            ["scripts", "run-all", "--category", "pipeline", "--dry-run"]
        )
        self.assertEqual(code, 0)
        for name in cli.BUILTIN_SPECS:
            if name == "build-dataset":
                self.assertIn("[IGNORE:sans cible] build-dataset", output)
                self.assertNotIn("[A_EXECUTER] build-dataset", output)
            else:
                self.assertIn(f"[A_EXECUTER] {name}", output)
        self.assertNotIn("audit-yolo", output)

        # Une cible explicitement configurée réintègre build-dataset.
        with tempfile.TemporaryDirectory() as tmp:
            data = copy.deepcopy(dict(load_params(ROOT / "params.yaml").data))
            data["build_dataset"]["output"] = str(Path(tmp) / "cible")
            params_path = Path(tmp) / "params.yaml"
            params_path.write_text(
                yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            code, output = _run_cli(
                [
                    "scripts",
                    "run-all",
                    "--category",
                    "pipeline",
                    "--dry-run",
                    "--params",
                    str(params_path),
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("[A_EXECUTER] build-dataset", output)
            self.assertNotIn("[IGNORE:sans cible] build-dataset", output)

        code, output = _run_cli(["scripts", "run", "inconnu"])
        self.assertEqual(code, 2)
        self.assertIn("script inconnu", output)

    def test_scripts_list_labels_and_label_filter(self) -> None:
        code, output = _run_cli(["scripts", "list"])
        self.assertEqual(code, 0)
        self.assertIn("LABELS", output)
        self.assertIn("visualisation", output)
        self.assertIn("mlflow", _run_cli(["labels"])[1])

        code, output = _run_cli(
            ["scripts", "list", "--label", "visualisation"]
        )
        self.assertEqual(code, 0)
        self.assertIn("visualize-aircraft-yolo", output)
        self.assertNotIn("validate-annotations", output)

        code, output = _run_cli(["scripts", "list", "--service", "local"])
        self.assertEqual(code, 0)
        self.assertIn("build-split-manifest", output)

        code, output = _run_cli(["scripts", "list", "--label", "inconnu"])
        self.assertEqual(code, 0)
        self.assertIn("Aucun script ne correspond au filtre.", output)

        code, output = _run_cli(
            ["scripts", "run-all", "--label", "pipeline", "--dry-run"]
        )
        self.assertEqual(code, 0)
        self.assertIn("[A_EXECUTER] build-split-manifest", output)
        self.assertNotIn("audit-yolo", output)

        code, output = _run_cli(
            ["scripts", "run-all", "--label", "inconnu", "--dry-run"]
        )
        self.assertEqual(code, 0)
        self.assertIn("Sélectionnés : 0 | Ignorés : 0", output)

    def test_labels_catalog_and_filters(self) -> None:
        for spec in cli.SCRIPTS:
            self.assertTrue(spec.labels, spec.name)
            self.assertTrue(spec.services, spec.name)
            self.assertTrue(all(label.strip() for label in spec.labels))

        commands = set(cli.COMMAND_LABELS_BY_COMMAND)
        for name in (
            "labels",
            "scripts list",
            "scripts run",
            "scripts run-all",
            "tests list",
            "tests run",
            "tests run-all",
            "pipeline run",
            "experiments log",
            "experiments list",
            "training plan",
            "training run",
            "models list",
            "models current",
            "models deploy",
            "models rollback",
            "metrics show",
            "deployments register",
            "params show",
            "params check",
            "sensors prepare",
            "sensors explore",
            "sensors baseline plan",
            "sensors baseline run",
            "sensors sequence plan",
            "sensors sequence run",
        ):
            self.assertIn(name, commands)
        for builtin in cli.BUILTIN_SPECS:
            self.assertIn(builtin, commands)
        for entry in cli.COMMAND_LABELS:
            self.assertTrue(entry.labels, entry.command)
            self.assertTrue(entry.services, entry.command)
            self.assertTrue(entry.purpose.strip(), entry.command)

        training_run = cli.COMMAND_LABELS_BY_COMMAND["training run"]
        for service in ("local", "mlflow", "prefect-server", "prefect-worker"):
            self.assertIn(service, training_run.services)
        experiments_log = cli.COMMAND_LABELS_BY_COMMAND["experiments log"]
        self.assertIn("mlflow", experiments_log.services)

        code, output = _run_cli(["labels"])
        self.assertEqual(code, 0)
        self.assertIn("python main.py experiments log", output)
        self.assertIn("python main.py training run", output)
        self.assertIn("python main.py models deploy", output)
        self.assertIn("python main.py metrics show", output)
        self.assertIn("python main.py deployments register", output)
        self.assertIn("SERVICES", output)
        self.assertIn("UTILISATION", output)

        code, output = _run_cli(["labels", "--service", "mlflow"])
        self.assertEqual(code, 0)
        self.assertIn("python main.py experiments log", output)
        self.assertIn("python main.py training run", output)
        self.assertNotIn("python main.py params show", output)

        code, output = _run_cli(["labels", "--label", "entrainement"])
        self.assertEqual(code, 0)
        self.assertIn("python main.py training plan", output)
        self.assertIn("python main.py training run", output)
        self.assertNotIn("python main.py experiments log", output)

        code, output = _run_cli(["labels", "--label", "inconnu"])
        self.assertEqual(code, 0)
        self.assertIn("Aucune commande ne correspond au filtre.", output)

    def test_docker_compose_services_have_aerosense_labels(self) -> None:
        compose = yaml.safe_load(
            (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        )
        services = compose["services"]
        for name in (
            "db",
            "mlflow",
            "prefect-server",
            "prefect-worker",
            "backend",
            "frontend",
            "prometheus",
            "grafana",
        ):
            labels = services[name].get("labels") or {}
            self.assertIn("aerosense.purpose", labels, name)
            self.assertIn("aerosense.labels", labels, name)
            self.assertIn("aerosense.commands", labels, name)
        self.assertIn(
            "mlflow", services["mlflow"]["labels"]["aerosense.labels"]
        )
        self.assertIn(
            "prefect",
            services["prefect-worker"]["labels"]["aerosense.labels"],
        )

    def test_docker_compose_orders_startup_with_healthchecks(self) -> None:
        compose = yaml.safe_load(
            (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        )
        services = compose["services"]

        for name, service in services.items():
            depends_on = service.get("depends_on") or {}
            for dependency, options in depends_on.items():
                self.assertEqual(
                    options.get("condition"),
                    "service_healthy",
                    f"{name} -> {dependency}",
                )
                self.assertIn(
                    "healthcheck",
                    services[dependency],
                    f"{dependency} doit exposer un healthcheck",
                )

        self.assertEqual(
            set(services["frontend"]["depends_on"]),
            {"backend", "mlflow", "prefect-server"},
        )
        self.assertEqual(
            set(services["backend"]["depends_on"]), {"db", "mlflow"}
        )
        self.assertEqual(
            set(services["prefect-worker"]["depends_on"]),
            {"backend", "mlflow", "prefect-server"},
        )
        self.assertEqual(
            services["backend"]["environment"]["DB_HOST"], "db"
        )
        self.assertEqual(
            services["frontend"]["environment"]["AEROSENSE_ROOT"],
            "/workspace",
        )
        backend = services["backend"]
        self.assertEqual(backend["environment"]["AEROSENSE_ROOT"], "/workspace")
        self.assertEqual(
            backend["environment"]["PREDICTION_HISTORY_DIR"],
            "/workspace/storage/api_predictions",
        )
        self.assertEqual(
            backend["environment"]["MODEL_REGISTRY_DIR"],
            "${MODEL_REGISTRY_DIR:-/workspace/storage/model_registry}",
        )
        self.assertEqual(
            backend["environment"]["TASK_METRICS_DIR"],
            "${TASK_METRICS_DIR:-/workspace/storage/observability}",
        )
        backend_mounts = backend["volumes"]
        for expected in (
            "./backend:/app",
            "./ml:/workspace/ml:ro",
            "./data:/workspace/data:ro",
            "./runs:/workspace/runs:ro",
            "./params.yaml:/workspace/params.yaml:ro",
            "./storage:/workspace/storage",
        ):
            self.assertIn(expected, backend_mounts)
        frontend_mounts = services["frontend"]["volumes"]
        for expected in (
            "./frontend:/app",
            "./data:/workspace/data:ro",
            "./runs:/workspace/runs:ro",
            "./params.yaml:/workspace/params.yaml:ro",
        ):
            self.assertIn(expected, frontend_mounts)
        worker_mounts = services["prefect-worker"]["volumes"]
        for expected in (
            "./ml:/app/ml",
            "./data:/app/data",
            "./runs:/app/runs",
            "./aerosence_workspace:/app/aerosence_workspace:ro",
            "./params.yaml:/app/params.yaml:ro",
            "./main.py:/app/main.py:ro",
        ):
            self.assertIn(expected, worker_mounts)

        self.assertEqual(
            services["prefect-server"]["image"],
            "prefecthq/prefect:3.9.9-python3.11",
        )
        worker = services["prefect-worker"]
        self.assertEqual(worker["working_dir"], "/app")
        self.assertEqual(worker["environment"]["PYTHONPATH"], "/app")
        worker_command = str(worker["command"])
        self.assertIn(
            "python main.py deployments register --work-pool default-agent-pool",
            worker_command,
        )
        self.assertLess(
            worker_command.index("deployments register"),
            worker_command.index("prefect worker start"),
        )
        self.assertIn(
            "deployments register --work-pool default-agent-pool &&",
            worker_command,
        )
        prefect_dockerfile = (
            ROOT / "ml" / "Dockerfile"
        ).read_text(encoding="utf-8")
        self.assertIn('"prefect==3.9.9"', prefect_dockerfile)
        self.assertIn('"mlflow==2.17.0"', prefect_dockerfile)

        app_source = (ROOT / "frontend" / "app.py").read_text(encoding="utf-8")
        self.assertIn("import streamlit as st", app_source)
        self.assertNotIn("from turtle import st", app_source)
        self.assertTrue((ROOT / "frontend" / ".streamlit" / "config.toml").is_file())
        self.assertTrue((ROOT / "frontend" / "app_pages" / "overview.py").is_file())
        self.assertTrue(
            (ROOT / "frontend" / "app_pages" / "new_prediction.py").is_file()
        )
        backend_dockerfile = (
            ROOT / "backend" / "Dockerfile"
        ).read_text(encoding="utf-8")
        self.assertIn("ultralytics", backend_dockerfile)
        self.assertIn("torch", backend_dockerfile)
        self.assertIn("libgl1", backend_dockerfile)

        self.assertEqual(
            set(services["prometheus"]["depends_on"]), {"backend"}
        )
        self.assertEqual(
            set(services["grafana"]["depends_on"]), {"prometheus"}
        )
        prometheus = services["prometheus"]
        self.assertTrue(
            prometheus["image"].startswith("prom/prometheus:"),
            prometheus["image"],
        )
        self.assertIn(
            "./monitoring/prometheus/prometheus.yml:/etc/prometheus/prometheus.yml:ro",
            prometheus["volumes"],
        )
        self.assertIn("prometheus_data", compose["volumes"])
        self.assertIn(
            "./monitoring/grafana/provisioning:/etc/grafana/provisioning:ro",
            services["grafana"]["volumes"],
        )
        prometheus_config = yaml.safe_load(
            (
                ROOT / "monitoring" / "prometheus" / "prometheus.yml"
            ).read_text(encoding="utf-8")
        )
        scrape = prometheus_config["scrape_configs"][0]
        self.assertEqual(scrape["job_name"], "aerosense-backend")
        self.assertEqual(
            scrape["metrics_path"], "/api/metrics/prometheus/"
        )
        self.assertEqual(
            scrape["static_configs"][0]["targets"], ["backend:8000"]
        )
        datasource = yaml.safe_load(
            (
                ROOT
                / "monitoring"
                / "grafana"
                / "provisioning"
                / "datasources"
                / "prometheus.yml"
            ).read_text(encoding="utf-8")
        )["datasources"][0]
        self.assertEqual(datasource["uid"], "aerosense-prometheus")
        self.assertEqual(datasource["url"], "http://prometheus:9090")
        self.assertTrue(datasource["isDefault"])
        dashboards_provider = yaml.safe_load(
            (
                ROOT
                / "monitoring"
                / "grafana"
                / "provisioning"
                / "dashboards"
                / "dashboards.yml"
            ).read_text(encoding="utf-8")
        )["providers"][0]
        self.assertEqual(
            dashboards_provider["options"]["path"],
            "/etc/grafana/provisioning/dashboards",
        )
        dashboard = json.loads(
            (
                ROOT
                / "monitoring"
                / "grafana"
                / "provisioning"
                / "dashboards"
                / "aerosense-observability.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(dashboard["uid"], "aerosense-observability")
        dashboard_text = json.dumps(dashboard)
        for metric in (
            "aerosense_tasks_records",
            "aerosense_task_runs",
            "aerosense_task_duration_milliseconds",
            "aerosense_predictions_detections",
            "aerosense_prediction_class_detections",
            "aerosense_model_active_info",
        ):
            self.assertIn(metric, dashboard_text)
        for panel in dashboard["panels"]:
            if panel.get("datasource"):
                self.assertEqual(
                    panel["datasource"]["uid"], "aerosense-prometheus"
                )
        self.assertIn(
            "PROMETHEUS_PORT=9090",
            (ROOT / ".env.example").read_text(encoding="utf-8"),
        )

    def test_tests_list_and_unknown_module(self) -> None:
        code, output = _run_cli(["tests", "list"])
        self.assertEqual(code, 0)
        for name in (
            "annotation_validator",
            "anomaly_detector",
            "grouping",
            "split_builder",
            "main_cli",
        ):
            self.assertIn(f"- {name}", output)

        code, output = _run_cli(["tests", "run", "module_inexistant"])
        self.assertEqual(code, 2)
        self.assertIn("Module de test introuvable", output)

    def test_pipeline_commands_on_synthetic_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = create_yolo_dataset(
                tmp_path / "dataset",
                {
                    "train": [
                        ("a.jpg", ["0 0.5 0.5 0.2 0.2"]),
                        ("b.jpg", ["1 0.5 0.5 0.2 0.2", "0 0.7 0.7 0.1 0.1"]),
                    ],
                    "valid": [
                        ("c.jpg", ["0 0.5 0.5 0.2 0.2"]),
                        ("d.jpg", []),
                    ],
                    "test": [
                        ("e.jpg", ["1 0.5 0.5 0.2 0.2"]),
                        ("f.jpg", ["0 0.5 0.5 0.2 0.2"]),
                    ],
                },
            )

            code, output = _run_cli(
                ["validate-annotations", "--dataset", str(dataset)]
            )
            self.assertEqual(code, 0)
            self.assertIn("Validation structurelle : OK", output)

            anomalies_csv = tmp_path / "anomalies.csv"
            code, output = _run_cli(
                [
                    "detect-anomalies",
                    "--dataset",
                    str(dataset),
                    "--output",
                    str(anomalies_csv),
                ]
            )
            self.assertEqual(code, 0)
            self.assertTrue(anomalies_csv.is_file())
            self.assertIn("Rapport CSV", output)

            reports_dir = tmp_path / "grouping_reports"
            code, output = _run_cli(
                [
                    "build-grouping",
                    "--dataset",
                    str(dataset),
                    "--physical-groups",
                    "none",
                    "--grouping-decisions",
                    "none",
                    "--near-duplicates",
                    "none",
                    "--output-dir",
                    str(reports_dir),
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("Groupes finaux        : 6", output)
            for filename in (
                "grouping_groups.csv",
                "grouping_conflicts.csv",
                "grouping_review.csv",
                "grouping_report.json",
            ):
                self.assertTrue((reports_dir / filename).is_file())

            manifest = tmp_path / "manifest" / "split_manifest.csv"
            summary = tmp_path / "manifest" / "summary.json"
            build_args = [
                "build-split-manifest",
                "--dataset",
                str(dataset),
                "--physical-groups",
                "none",
                "--grouping-decisions",
                "none",
                "--near-duplicates",
                "none",
                "--output",
                str(manifest),
                "--summary",
                str(summary),
                "--seed",
                "7",
                "--restarts",
                "2",
                "--max-iterations",
                "50",
            ]
            code, output = _run_cli(build_args)
            self.assertEqual(code, 0)
            self.assertIn("Manifeste :", output)
            self.assertTrue(manifest.is_file())
            self.assertTrue(summary.is_file())
            summary_data = json.loads(summary.read_text(encoding="utf-8"))
            self.assertEqual(summary_data["stats"]["totals"]["images"], 6)
            self.assertTrue(summary_data["validation"]["is_valid"])

            code, output = _run_cli(
                ["check-split-manifest", "--manifest", str(manifest)]
            )
            self.assertEqual(code, 0)
            self.assertIn("Contrôle de fuite : OK", output)

            audit_dir = tmp_path / "audit"
            code, output = _run_cli(
                [
                    "audit-dataset",
                    "--dataset",
                    str(dataset),
                    "--manifest",
                    str(manifest),
                    "--summary",
                    str(summary),
                    "--output-dir",
                    str(audit_dir),
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("Statut   : OK", output)
            self.assertIn("Distributions du split candidat", output)
            for filename in (
                "dataset_audit.json",
                "split_distributions.csv",
                "group_transitions.csv",
            ):
                self.assertTrue((audit_dir / filename).is_file())

            corrections = tmp_path / "metadata" / "annotation_corrections.csv"
            review_dir = tmp_path / "review"
            code, output = _run_cli(
                [
                    "review-annotations",
                    "--dataset",
                    str(dataset),
                    "--manifest",
                    str(manifest),
                    "--corrections",
                    str(corrections),
                    "--output-dir",
                    str(review_dir),
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("REVUE DES ANNOTATIONS", output)
            self.assertIn("Journal correction:", output)
            self.assertTrue(corrections.is_file())
            for filename in (
                "annotation_review_queue.csv",
                "annotation_review_summary.json",
            ):
                self.assertTrue((review_dir / filename).is_file())

            # Sans création du journal : aucune écriture de ce fichier.
            absent_log = tmp_path / "metadata" / "absent_log.csv"
            code, output = _run_cli(
                [
                    "review-annotations",
                    "--dataset",
                    str(dataset),
                    "--manifest",
                    str(manifest),
                    "--corrections",
                    str(absent_log),
                    "--output-dir",
                    str(tmp_path / "review_no_log"),
                    "--no-create-log",
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("(absent)", output)
            self.assertFalse(absent_log.exists())

            # Construction d'une nouvelle version : simulation, garde-fous, build réel.
            target = tmp_path / "v3_output" / "aircraft_damage_detection_v3"
            code, output = _run_cli(["build-dataset", "--dry-run"])
            self.assertEqual(code, 2)
            self.assertIn("Préciser --version", output)

            code, output = _run_cli(
                [
                    "build-dataset",
                    "--dataset",
                    str(dataset),
                    "--manifest",
                    str(manifest),
                    "--summary",
                    str(summary),
                    "--version",
                    "v2",
                    "--dry-run",
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("immuable", output)

            code, output = _run_cli(
                [
                    "build-dataset",
                    "--dataset",
                    str(dataset),
                    "--manifest",
                    str(manifest),
                    "--summary",
                    str(summary),
                    "--output",
                    str(target),
                    "--dry-run",
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("SIMULATION (--dry-run)", output)
            self.assertIn("Statut      : OK", output)
            self.assertFalse(target.exists())

            code, output = _run_cli(
                [
                    "build-dataset",
                    "--dataset",
                    str(dataset),
                    "--manifest",
                    str(manifest),
                    "--summary",
                    str(summary),
                    "--output",
                    str(target),
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("Dataset créé :", output)
            self.assertTrue((target / "data.yaml").is_file())
            self.assertTrue((target / "dataset_provenance.json").is_file())
            self.assertTrue((target / "train" / "images").is_dir())

            # Refus d'écraser une cible existante.
            code, output = _run_cli(
                [
                    "build-dataset",
                    "--dataset",
                    str(dataset),
                    "--manifest",
                    str(manifest),
                    "--summary",
                    str(summary),
                    "--output",
                    str(target),
                ]
            )
            self.assertEqual(code, 1)
            self.assertIn("existe déjà", output)

            # Même commande via le lanceur de scripts intégré.
            second_manifest = tmp_path / "manifest2" / "split_manifest.csv"
            second_summary = tmp_path / "manifest2" / "summary.json"
            code, output = _run_cli(
                [
                    "scripts",
                    "run",
                    "build-split-manifest",
                    "--",
                    "--dataset",
                    str(dataset),
                    "--physical-groups",
                    "none",
                    "--grouping-decisions",
                    "none",
                    "--near-duplicates",
                    "none",
                    "--output",
                    str(second_manifest),
                    "--summary",
                    str(second_summary),
                    "--seed",
                    "7",
                    "--restarts",
                    "2",
                    "--max-iterations",
                    "50",
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(manifest.read_bytes(), second_manifest.read_bytes())

            # Introduire volontairement une fuite de groupe.
            with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                fieldnames = list(reader.fieldnames or [])
                rows = list(reader)
            self.assertEqual(len(rows), 6)
            leaked = rows[0]["group_id"]
            rows[1]["group_id"] = leaked
            rows[1]["new_split"] = (
                "test" if rows[0]["new_split"] != "test" else "train"
            )
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

            code, output = _run_cli(
                ["check-split-manifest", "--manifest", str(manifest)]
            )
            self.assertEqual(code, 1)
            self.assertIn("Contrôle de fuite : ECHEC", output)

            # Un conflit de métadonnées bloque la génération du manifeste.
            physical = tmp_path / "physical.csv"
            physical.write_text(
                "image,physical_group_id,observation_id,relation,source,"
                "confidence,reviewed_by,notes,method,score,threshold\n"
                "image_absente.jpg,aircraft_001,obs_001,"
                "same_damage_different_view,manual,high,human,,,\n",
                encoding="utf-8",
            )
            code, output = _run_cli(
                [
                    "build-split-manifest",
                    "--dataset",
                    str(dataset),
                    "--physical-groups",
                    str(physical),
                    "--grouping-decisions",
                    "none",
                    "--near-duplicates",
                    "none",
                    "--output",
                    str(tmp_path / "blocked.csv"),
                ]
            )
            self.assertEqual(code, 1)
            self.assertIn("Conflits de métadonnées bloquants", output)
            self.assertFalse((tmp_path / "blocked.csv").exists())

    def test_params_commands_and_invalid_params_file(self) -> None:
        code, output = _run_cli(["params", "check"])
        self.assertEqual(code, 0)
        self.assertIn("Paramètres valides", output)
        self.assertIn("params.yaml", output)

        code, output = _run_cli(["params", "show"])
        self.assertEqual(code, 0)
        self.assertIn("Fichier :", output)
        self.assertIn("split:", output)
        self.assertIn("aircraft_damage_detection_v2", output)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            code, output = _run_cli(
                ["--params", str(tmp_path / "absent.yaml"), "params", "check"]
            )
            self.assertEqual(code, 2)
            self.assertIn("introuvable", output)

            data = copy.deepcopy(dict(load_params(ROOT / "params.yaml").data))
            data["split"]["restarts"] = 0
            bad_path = _write_params(tmp_path / "bad_params.yaml", data)
            code, output = _run_cli(
                ["params", "check", "--params", str(bad_path)]
            )
            self.assertEqual(code, 2)
            self.assertIn("Paramètres invalides", output)
            self.assertIn("restarts", output)

            data = copy.deepcopy(dict(load_params(ROOT / "params.yaml").data))
            data["paths"]["dataset"] = "data/custom_ds"
            custom_path = _write_params(
                tmp_path / "custom" / "params.yaml", data
            )
            code, output = _run_cli(
                ["params", "show", "--params", str(custom_path)]
            )
            self.assertEqual(code, 0)
            expected = (
                tmp_path / "custom" / "data" / "custom_ds"
            ).resolve().as_posix()
            self.assertIn(expected, output)

    def test_params_file_controls_pipeline_and_cli_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = create_yolo_dataset(
                tmp_path / "dataset",
                {
                    "train": [
                        ("a.jpg", ["0 0.5 0.5 0.2 0.2"]),
                        (
                            "b.jpg",
                            ["1 0.5 0.5 0.02 0.02", "0 0.7 0.7 0.1 0.1"],
                        ),
                    ],
                    "valid": [
                        ("c.jpg", ["0 0.5 0.5 0.2 0.2"]),
                        ("d.jpg", []),
                    ],
                    "test": [
                        ("e.jpg", ["1 0.5 0.5 0.2 0.2"]),
                        ("f.jpg", ["0 0.5 0.5 0.2 0.2"]),
                    ],
                },
            )
            run_dir = tmp_path / "from_params"
            manifest = run_dir / "manifest.csv"
            summary = run_dir / "summary.json"
            corrections = run_dir / "corrections.csv"
            anomaly_csv = run_dir / "anomalies.csv"
            grouping_dir = run_dir / "grouping"
            audit_dir = run_dir / "audit"
            review_dir = run_dir / "review"

            data = copy.deepcopy(
                dict(load_params(ROOT / "params.yaml").data)
            )
            data["paths"].update(
                {
                    "dataset": str(dataset),
                    "physical_groups": None,
                    "grouping_decisions": None,
                    "near_duplicates": None,
                    "manifest": str(manifest),
                    "summary": str(summary),
                    "annotation_corrections": str(corrections),
                    "anomaly_csv": str(anomaly_csv),
                    "grouping_reports": str(grouping_dir),
                    "audit_reports": str(audit_dir),
                    "review_reports": str(review_dir),
                }
            )
            data["grouping"] = {
                "near_duplicate_max_distance": 4,
                "use_filename_heuristic": False,
            }
            data["split"] = {
                "ratios": {"train": 0.5, "valid": 0.25, "test": 0.25},
                "seed": 13,
                "restarts": 3,
                "max_iterations": 60,
            }
            data["anomaly_detector"]["min_area_ratio"] = 0.2
            data["audit"]["target_ratios"] = {
                "train": 0.5,
                "valid": 0.25,
                "test": 0.25,
            }
            data["review"]["create_correction_log"] = False
            data["build_dataset"] = {"version": None, "output": None}
            params_path = _write_params(
                tmp_path / "config" / "params.yaml", data
            )

            # 1. build-grouping sans aucun argument CLI : tout vient de params.yaml.
            code, output = _run_cli(
                ["build-grouping", "--params", str(params_path)]
            )
            self.assertEqual(code, 0)
            self.assertIn("Groupes finaux        : 6", output)
            self.assertTrue(
                (grouping_dir / "grouping_report.json").is_file()
            )
            grouping_report = json.loads(
                (grouping_dir / "grouping_report.json").read_text(
                    encoding="utf-8"
                )
            )
            gp = grouping_report["parameters"]
            self.assertEqual(gp["dataset"], dataset.resolve().as_posix())
            self.assertEqual(gp["near_duplicate_max_distance"], 4)
            self.assertIs(gp["use_filename_heuristic"], False)
            self.assertIsNone(gp["physical_groups_csv"])
            self.assertIsNone(gp["grouping_decisions_csv"])
            self.assertIsNone(gp["near_duplicates_csv"])

            # 2. build-split-manifest : chemins, ratios et paramètres de split.
            code, output = _run_cli(
                ["build-split-manifest", "--params", str(params_path)]
            )
            self.assertEqual(code, 0)
            self.assertTrue(manifest.is_file())
            self.assertTrue(summary.is_file())
            summary_data = json.loads(summary.read_text(encoding="utf-8"))
            self.assertEqual(
                summary_data["split_parameters"]["seed"], 13
            )
            self.assertEqual(
                summary_data["split_parameters"]["restarts"], 3
            )
            self.assertEqual(
                summary_data["split_parameters"]["max_iterations"], 60
            )
            self.assertEqual(
                summary_data["split_parameters"]["ratios"],
                {"test": 0.25, "train": 0.5, "valid": 0.25},
            )
            self.assertEqual(
                summary_data["grouping_parameters"][
                    "near_duplicate_max_distance"
                ],
                4,
            )
            self.assertIs(
                summary_data["grouping_parameters"][
                    "use_filename_heuristic"
                ],
                False,
            )

            # 3. Les options CLI ont priorité sur params.yaml.
            override_manifest = tmp_path / "override" / "manifest.csv"
            override_summary = tmp_path / "override" / "summary.json"
            code, output = _run_cli(
                [
                    "build-split-manifest",
                    "--params",
                    str(params_path),
                    "--seed",
                    "77",
                    "--restarts",
                    "2",
                    "--max-iterations",
                    "40",
                    "--output",
                    str(override_manifest),
                    "--summary",
                    str(override_summary),
                ]
            )
            self.assertEqual(code, 0)
            override_data = json.loads(
                override_summary.read_text(encoding="utf-8")
            )
            self.assertEqual(
                override_data["split_parameters"]["seed"], 77
            )
            self.assertEqual(
                override_data["split_parameters"]["restarts"], 2
            )
            self.assertEqual(
                override_data["split_parameters"]["max_iterations"], 40
            )
            self.assertEqual(
                override_data["split_parameters"]["ratios"],
                {"test": 0.25, "train": 0.5, "valid": 0.25},
            )

            # 4. Même configuration via le lanceur de scripts intégré.
            code, output = _run_cli(
                [
                    "scripts",
                    "run",
                    "check-split-manifest",
                    "--params",
                    str(params_path),
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("Contrôle de fuite : OK", output)

            # 5. audit-dataset : dataset, manifeste et ratios cibles de params.
            code, output = _run_cli(
                ["audit-dataset", "--params", str(params_path)]
            )
            self.assertEqual(code, 0)
            audit_json = json.loads(
                (audit_dir / "dataset_audit.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                audit_json["parameters"]["dataset"],
                dataset.resolve().as_posix(),
            )
            self.assertEqual(
                audit_json["parameters"]["manifest"],
                manifest.resolve().as_posix(),
            )
            self.assertEqual(
                audit_json["parameters"]["target_ratios"],
                {"test": 0.25, "train": 0.5, "valid": 0.25},
            )

            # 6. review-annotations : seuils du détecteur et journal désactivé.
            code, output = _run_cli(
                ["review-annotations", "--params", str(params_path)]
            )
            self.assertEqual(code, 0)
            self.assertFalse(corrections.exists())
            review_summary = json.loads(
                (review_dir / "annotation_review_summary.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                review_summary["correction_log"]["action"], "absent"
            )
            self.assertEqual(
                review_summary["parameters"]["detector_thresholds"][
                    "min_area_ratio"
                ],
                0.2,
            )

            # 7. detect-anomalies : seuils de params.yaml réellement appliqués.
            code, output = _run_cli(
                ["detect-anomalies", "--params", str(params_path)]
            )
            self.assertEqual(code, 0)
            self.assertTrue(anomaly_csv.is_file())
            with anomaly_csv.open(
                "r", encoding="utf-8-sig", newline=""
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(
                any(
                    row["anomaly_type"] == "very_small_area"
                    and float(row["threshold"]) == 0.2
                    for row in rows
                )
            )

            # 8. build-dataset : cible relative résolue depuis params.yaml.
            build_data = copy.deepcopy(data)
            build_data["build_dataset"] = {
                "version": None,
                "output": "built/from_params_v3",
            }
            build_params = _write_params(
                tmp_path / "config" / "params_build.yaml", build_data
            )
            target = (tmp_path / "config" / "built" / "from_params_v3").resolve()
            code, output = _run_cli(
                [
                    "build-dataset",
                    "--params",
                    str(build_params),
                    "--dry-run",
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("SIMULATION (--dry-run)", output)
            self.assertFalse(target.exists())

            code, output = _run_cli(
                ["build-dataset", "--params", str(build_params)]
            )
            self.assertEqual(code, 0)
            self.assertIn("Dataset créé :", output)
            self.assertTrue((target / "data.yaml").is_file())
            provenance = json.loads(
                (target / "dataset_provenance.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                provenance["source_dataset"],
                dataset.resolve().as_posix(),
            )

            # 9. Version v3 définie dans params.yaml (sans création).
            version_data = copy.deepcopy(data)
            processed = tmp_path / "processed_from_params"
            version_data["paths"]["processed_vision"] = str(processed)
            version_data["build_dataset"] = {
                "version": "v3",
                "output": None,
            }
            version_params = _write_params(
                tmp_path / "config" / "params_version.yaml", version_data
            )
            code, output = _run_cli(
                [
                    "build-dataset",
                    "--params",
                    str(version_params),
                    "--dry-run",
                ]
            )
            self.assertEqual(code, 0)
            expected_target = processed / "aircraft_damage_detection_v3"
            self.assertIn(str(expected_target), output)
            self.assertFalse(expected_target.exists())


if __name__ == "__main__":
    unittest.main()
