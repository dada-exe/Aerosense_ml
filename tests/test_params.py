"""Tests unitaires du chargement et de la validation de params.yaml."""

from __future__ import annotations

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

import yaml

from ml.prefect.vision.params import (
    ParamsError,
    format_params,
    load_params,
    validate_params,
)

ROOT = Path(__file__).resolve().parents[1]


def _base_data() -> dict:
    return copy.deepcopy(dict(load_params(ROOT / "params.yaml").data))


def _write_yaml(path: Path, data: object) -> Path:
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


class ParamsTests(unittest.TestCase):
    def test_root_params_file_is_valid_and_has_expected_defaults(self) -> None:
        params_path = ROOT / "params.yaml"
        self.assertTrue(params_path.is_file())
        params = load_params(params_path)

        self.assertEqual(params.value("schema_version"), 1)
        self.assertEqual(params.source_path, params_path.resolve())
        self.assertEqual(params.base_dir, ROOT.resolve())
        self.assertEqual(
            params.sha256,
            hashlib.sha256(params_path.read_bytes()).hexdigest(),
        )
        self.assertEqual(len(params.sha256), 64)

        self.assertEqual(
            params.path("paths.dataset"),
            (ROOT / "data/processed/vision/aircraft_damage_detection_v2").resolve(),
        )
        self.assertEqual(
            params.path("paths.processed_vision"),
            (ROOT / "data/processed/vision").resolve(),
        )
        self.assertEqual(
            params.path("paths.manifest"),
            (ROOT / "data/metadata/vision/split_manifest.csv").resolve(),
        )
        self.assertIsNone(params.path("paths.summary"))
        self.assertEqual(
            params.path("paths.near_duplicates"),
            (
                ROOT
                / "aerosence_workspace/aircraft_image_audit/perceptual_duplicates.csv"
            ).resolve(),
        )
        self.assertEqual(
            params.path("paths.anomaly_csv"),
            (
                ROOT
                / "runs/vision/anomaly_audit/annotation_anomalies.csv"
            ).resolve(),
        )
        self.assertEqual(
            params.path("paths.grouping_reports"),
            (ROOT / "runs/vision/grouping_audit").resolve(),
        )
        self.assertEqual(
            params.path("paths.audit_reports"),
            (ROOT / "runs/vision/dataset_audit").resolve(),
        )
        self.assertEqual(
            params.path("paths.review_reports"),
            (ROOT / "runs/vision/annotation_review").resolve(),
        )

        self.assertEqual(params.value("grouping.near_duplicate_max_distance"), 2)
        self.assertIs(params.value("grouping.use_filename_heuristic"), True)
        self.assertEqual(
            params.value("split.ratios"),
            {"train": 0.70, "valid": 0.15, "test": 0.15},
        )
        self.assertEqual(params.value("split.seed"), 42)
        self.assertEqual(params.value("split.restarts"), 8)
        self.assertEqual(params.value("split.max_iterations"), 500)
        self.assertEqual(
            params.value("anomaly_detector"),
            {
                "min_area_ratio": 0.001,
                "min_side_px": 16.0,
                "max_aspect_ratio": 8.0,
                "overlap_threshold": 0.50,
                "duplicate_threshold": 0.85,
            },
        )
        self.assertEqual(
            params.value("audit.target_ratios"),
            {"train": 0.70, "valid": 0.15, "test": 0.15},
        )
        self.assertIs(params.value("review.create_correction_log"), True)
        self.assertIsNone(params.value("build_dataset.version"))
        self.assertIsNone(params.value("build_dataset.output"))
        self.assertEqual(
            params.path("experiments.tracking_dir"),
            (ROOT / "runs/vision/experiments").resolve(),
        )
        self.assertIsNone(params.value("experiments.mlflow_tracking_uri"))
        self.assertEqual(
            params.value("experiments.mlflow_experiment"),
            "aerosense-vision",
        )
        self.assertEqual(
            params.path("training.data"),
            (
                ROOT
                / "data/processed/vision/aircraft_damage_detection_v2/data.yaml"
            ).resolve(),
        )
        self.assertEqual(
            params.path("training.project"),
            (ROOT / "runs/vision").resolve(),
        )
        self.assertIsNone(params.path("training.resume_checkpoint"))
        self.assertEqual(params.value("training.model"), "yolo11n.pt")
        self.assertEqual(params.value("training.epochs"), 100)
        self.assertEqual(params.value("training.imgsz"), 640)
        self.assertEqual(params.value("training.batch"), 8)
        self.assertEqual(params.value("training.device"), "0")
        self.assertEqual(params.value("training.workers"), 0)
        self.assertEqual(params.value("training.patience"), 20)
        self.assertEqual(params.value("training.seed"), 42)
        self.assertIs(params.value("training.deterministic"), True)
        self.assertIs(params.value("training.amp"), True)
        self.assertIs(params.value("training.cache"), False)
        self.assertEqual(params.value("training.optimizer"), "auto")
        self.assertIs(params.value("training.pretrained"), True)
        self.assertIs(params.value("training.plots"), True)
        self.assertIs(params.value("training.save"), True)
        self.assertEqual(params.value("training.save_period"), 10)
        self.assertIs(params.value("training.verbose"), True)
        self.assertEqual(params.value("training.name"), "yolo11n_baseline")
        self.assertIs(params.value("training.exist_ok"), False)
        self.assertIs(params.value("training.resume"), False)

        self.assertEqual(
            params.path("evaluation.data"),
            (
                ROOT
                / "data/processed/vision/aircraft_damage_detection_v2/data.yaml"
            ).resolve(),
        )
        self.assertEqual(
            params.path("evaluation.model"),
            (ROOT / "runs/vision/yolo11n_baseline-2/weights/best.pt").resolve(),
        )
        self.assertEqual(
            params.path("evaluation.output_dir"),
            (ROOT / "runs/vision/evaluation").resolve(),
        )
        self.assertEqual(params.value("evaluation.split"), "test")
        self.assertEqual(params.value("evaluation.imgsz"), 640)
        self.assertEqual(params.value("evaluation.batch"), 8)
        self.assertEqual(params.value("evaluation.conf"), 0.001)
        self.assertEqual(params.value("evaluation.iou"), 0.6)
        self.assertEqual(params.value("evaluation.name"), "yolo11n_baseline-2")
        self.assertIs(params.value("evaluation.exist_ok"), False)
        self.assertEqual(
            params.path("inference.model"),
            (ROOT / "runs/vision/yolo11n_baseline-2/weights/best.pt").resolve(),
        )
        self.assertEqual(
            params.path("inference.source"),
            (
                ROOT
                / "data/processed/vision/aircraft_damage_detection_v2/test/images"
            ).resolve(),
        )
        self.assertEqual(
            params.path("inference.project"),
            (ROOT / "runs/vision/predictions").resolve(),
        )
        self.assertEqual(params.value("inference.conf"), 0.25)
        self.assertEqual(params.value("inference.iou"), 0.7)
        self.assertEqual(params.value("inference.max_det"), 300)
        self.assertIs(params.value("inference.save"), True)
        self.assertIs(params.value("inference.save_txt"), False)
        self.assertIs(params.value("inference.save_conf"), True)

        self.assertEqual(
            params.path("sensors.ae_features_dir"),
            (
                ROOT
                / "data/raw/sensors/Acoustic emission dataset of single-stiffener "
                "composite panels subjected to impact and run-to-failure fatigue "
                "loading/AE-Features (statistical features)"
            ).resolve(),
        )
        self.assertEqual(
            params.path("sensors.shm_file"),
            (ROOT / "data/raw/sensors/vibration_shm/SHM_XB2.mat").resolve(),
        )
        self.assertEqual(
            params.path("sensors.processed_dir"),
            (ROOT / "data/processed/sensors").resolve(),
        )
        self.assertEqual(
            params.value("sensors.split.ratios"),
            {"train": 0.67, "valid": 0.16, "test": 0.17},
        )
        self.assertEqual(params.value("sensors.split.seed"), 42)
        self.assertEqual(params.value("sensors.baseline.name"), "ae_phase_logreg")
        self.assertEqual(params.value("sensors.baseline.early_fraction"), 0.2)
        self.assertEqual(params.value("sensors.baseline.late_fraction"), 0.2)
        self.assertEqual(params.value("sensors.baseline.max_iter"), 1000)
        self.assertEqual(params.value("sensors.sequence.name"), "ae_phase_cnn1d")
        self.assertEqual(params.value("sensors.sequence.architecture"), "cnn1d")
        self.assertEqual(params.value("sensors.sequence.sequence_length"), 8)
        self.assertEqual(params.value("sensors.sequence.stride"), 8)
        self.assertEqual(params.value("sensors.sequence.hidden_size"), 32)
        self.assertEqual(params.value("sensors.sequence.epochs"), 30)
        self.assertEqual(params.value("sensors.sequence.batch_size"), 32)
        self.assertEqual(params.value("sensors.sequence.learning_rate"), 0.001)
        self.assertEqual(params.value("sensors.sequence.weight_decay"), 0.0001)
        self.assertEqual(params.value("sensors.sequence.feature_clip"), 10.0)
        self.assertEqual(params.value("sensors.sequence.grad_clip"), 1.0)
        self.assertEqual(
            params.value("sensors.sequence.early_stopping_patience"), 5
        )
        self.assertEqual(params.value("sensors.sequence.seed"), 42)
        self.assertEqual(params.value("sensors.sequence.device"), "cpu")
        self.assertEqual(params.value("sensors.shm.window_seconds"), 2.0)
        self.assertEqual(params.value("sensors.shm.overlap"), 0.5)
        self.assertIsNone(params.value("sensors.mlflow_tracking_uri"))
        self.assertEqual(
            params.value("sensors.mlflow_experiment"), "aerosense-sensors"
        )

        effective = params.effective_data()
        self.assertEqual(
            effective["paths"]["dataset"],
            params.path("paths.dataset").as_posix(),
        )
        self.assertIsNone(effective["paths"]["summary"])
        self.assertIsNone(effective["build_dataset"]["output"])
        self.assertEqual(
            effective["experiments"]["tracking_dir"],
            params.path("experiments.tracking_dir").as_posix(),
        )
        self.assertEqual(
            effective["training"]["data"],
            params.path("training.data").as_posix(),
        )
        self.assertEqual(
            effective["training"]["project"],
            params.path("training.project").as_posix(),
        )
        self.assertIsNone(effective["training"]["resume_checkpoint"])
        self.assertEqual(
            effective["evaluation"]["data"],
            params.path("evaluation.data").as_posix(),
        )
        self.assertEqual(
            effective["evaluation"]["model"],
            params.path("evaluation.model").as_posix(),
        )
        self.assertEqual(
            effective["evaluation"]["output_dir"],
            params.path("evaluation.output_dir").as_posix(),
        )
        self.assertEqual(
            effective["inference"]["model"],
            params.path("inference.model").as_posix(),
        )
        self.assertEqual(
            effective["inference"]["source"],
            params.path("inference.source").as_posix(),
        )
        self.assertEqual(
            effective["inference"]["project"],
            params.path("inference.project").as_posix(),
        )
        self.assertEqual(
            effective["sensors"]["processed_dir"],
            params.path("sensors.processed_dir").as_posix(),
        )
        self.assertEqual(
            effective["sensors"]["ae_features_dir"],
            params.path("sensors.ae_features_dir").as_posix(),
        )
        self.assertIsNone(effective["sensors"]["mlflow_tracking_uri"])
        rendered = format_params(params)
        self.assertIn("paths:", rendered)
        self.assertIn("split:", rendered)
        self.assertIn("aircraft_damage_detection_v2", rendered)
        self.assertFalse(rendered.endswith("\n"))

    def test_relative_paths_resolve_from_params_file_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config_dir = tmp_path / "config"
            config_dir.mkdir()
            data = _base_data()
            data["paths"]["dataset"] = "data/ds"
            data["paths"]["processed_vision"] = "data/processed"
            data["paths"]["manifest"] = "meta/manifest.csv"
            data["paths"]["summary"] = "meta/summary.json"
            data["paths"]["physical_groups"] = None
            data["paths"]["grouping_decisions"] = "none"
            data["paths"]["near_duplicates"] = "-"
            data["paths"]["anomaly_csv"] = "out/anomalies.csv"
            data["paths"]["grouping_reports"] = "out/grouping"
            data["paths"]["audit_reports"] = "out/audit"
            data["paths"]["review_reports"] = "out/review"
            data["build_dataset"]["output"] = "out/custom_v3"
            data["experiments"]["tracking_dir"] = "runs/tracking"
            data["training"]["data"] = "data/ds/data.yaml"
            data["training"]["project"] = "out/runs"
            data["training"]["resume"] = True
            data["training"]["resume_checkpoint"] = "out/checkpoints/last.pt"
            data["evaluation"]["data"] = "data/eval/data.yaml"
            data["evaluation"]["model"] = "out/models/best.pt"
            data["evaluation"]["output_dir"] = "out/eval"
            data["inference"]["model"] = "out/models/best.pt"
            data["inference"]["source"] = "data/images"
            data["inference"]["project"] = "out/predictions"
            params_path = _write_yaml(config_dir / "params.yaml", data)

            params = load_params(params_path)

            self.assertEqual(params.base_dir, config_dir.resolve())
            self.assertEqual(
                params.path("paths.dataset"), (config_dir / "data/ds").resolve()
            )
            self.assertEqual(
                params.path("paths.manifest"),
                (config_dir / "meta/manifest.csv").resolve(),
            )
            self.assertEqual(
                params.path("paths.summary"),
                (config_dir / "meta/summary.json").resolve(),
            )
            self.assertIsNone(params.path("paths.physical_groups"))
            self.assertIsNone(params.path("paths.grouping_decisions"))
            self.assertIsNone(params.path("paths.near_duplicates"))
            self.assertEqual(
                params.path("build_dataset.output"),
                (config_dir / "out/custom_v3").resolve(),
            )
            self.assertEqual(
                params.effective_data()["build_dataset"]["output"],
                (config_dir / "out/custom_v3").resolve().as_posix(),
            )
            self.assertEqual(
                params.path("experiments.tracking_dir"),
                (config_dir / "runs/tracking").resolve(),
            )
            self.assertEqual(
                params.effective_data()["experiments"]["tracking_dir"],
                (config_dir / "runs/tracking").resolve().as_posix(),
            )
            self.assertEqual(
                params.path("training.data"),
                (config_dir / "data/ds/data.yaml").resolve(),
            )
            self.assertEqual(
                params.path("training.project"),
                (config_dir / "out/runs").resolve(),
            )
            self.assertEqual(
                params.path("training.resume_checkpoint"),
                (config_dir / "out/checkpoints/last.pt").resolve(),
            )
            self.assertEqual(
                params.path("evaluation.data"),
                (config_dir / "data/eval/data.yaml").resolve(),
            )
            self.assertEqual(
                params.path("evaluation.model"),
                (config_dir / "out/models/best.pt").resolve(),
            )
            self.assertEqual(
                params.path("evaluation.output_dir"),
                (config_dir / "out/eval").resolve(),
            )
            self.assertEqual(
                params.effective_data()["inference"]["project"],
                (config_dir / "out/predictions").resolve().as_posix(),
            )

            # Un chemin absolu reste inchangé.
            absolute = tmp_path / "absolute_ds"
            data["paths"]["dataset"] = str(absolute)
            absolute_path = _write_yaml(config_dir / "params_abs.yaml", data)
            self.assertEqual(
                load_params(absolute_path).path("paths.dataset"), absolute.resolve()
            )

    def test_validate_params_rejects_invalid_configurations(self) -> None:
        cases: list[tuple[str, object]] = []

        data = _base_data()
        data["inconnu"] = 1
        cases.append(("clé racine inconnue", data))

        data = _base_data()
        del data["split"]
        cases.append(("section manquante", data))

        data = _base_data()
        data["schema_version"] = 2
        cases.append(("schema_version", data))

        data = _base_data()
        data["schema_version"] = "1"
        cases.append(("schema_version texte", data))

        data = _base_data()
        data["paths"]["inconnu"] = "x"
        cases.append(("clé paths inconnue", data))

        data = _base_data()
        data["paths"]["dataset"] = None
        cases.append(("dataset null", data))

        data = _base_data()
        data["paths"]["dataset"] = 123
        cases.append(("dataset non texte", data))

        data = _base_data()
        data["paths"]["dataset"] = ""
        cases.append(("dataset vide", data))

        data = _base_data()
        data["grouping"]["near_duplicate_max_distance"] = -1
        cases.append(("distance négative", data))

        data = _base_data()
        data["grouping"]["use_filename_heuristic"] = "oui"
        cases.append(("heuristique non booléenne", data))

        data = _base_data()
        data["split"]["ratios"]["train"] = 0.80
        cases.append(("somme ratios", data))

        data = _base_data()
        data["split"]["ratios"]["train"] = 0.0
        data["split"]["ratios"]["valid"] = 0.85
        cases.append(("ratio nul", data))

        data = _base_data()
        data["split"]["ratios"]["autre"] = 0.0
        cases.append(("split inconnu", data))

        data = _base_data()
        data["split"]["restarts"] = 0
        cases.append(("restarts", data))

        data = _base_data()
        data["split"]["max_iterations"] = -1
        cases.append(("max_iterations", data))

        data = _base_data()
        data["split"]["seed"] = "42"
        cases.append(("seed texte", data))

        data = _base_data()
        data["anomaly_detector"]["min_area_ratio"] = 0
        cases.append(("min_area_ratio", data))

        data = _base_data()
        data["anomaly_detector"]["max_aspect_ratio"] = 0.5
        cases.append(("max_aspect_ratio", data))

        data = _base_data()
        data["anomaly_detector"]["duplicate_threshold"] = 0.4
        cases.append(("seuils incohérents", data))

        data = _base_data()
        data["audit"]["target_ratios"] = {"train": 0.5, "valid": 0.5}
        cases.append(("ratios audit incomplets", data))

        data = _base_data()
        data["review"]["create_correction_log"] = "non"
        cases.append(("review non booléen", data))

        data = _base_data()
        data["build_dataset"]["version"] = "v2"
        cases.append(("version historique", data))

        data = _base_data()
        data["build_dataset"]["version"] = "3"
        cases.append(("version mauvaise forme", data))

        data = _base_data()
        data["build_dataset"]["version"] = "v3"
        data["build_dataset"]["output"] = "un/dossier"
        cases.append(("version et output", data))

        data = _base_data()
        data["experiments"]["tracking_dir"] = None
        cases.append(("tracking_dir null", data))

        data = _base_data()
        data["experiments"]["mlflow_tracking_uri"] = "   "
        cases.append(("uri mlflow vide", data))

        data = _base_data()
        data["experiments"]["mlflow_experiment"] = ""
        cases.append(("expérience mlflow vide", data))

        data = _base_data()
        data["experiments"]["inconnu"] = "x"
        cases.append(("clé experiments inconnue", data))

        data = _base_data()
        data["training"]["inconnu"] = "x"
        cases.append(("clé training inconnue", data))

        data = _base_data()
        del data["training"]
        cases.append(("section training absente", data))

        data = _base_data()
        data["training"]["data"] = None
        cases.append(("training.data null", data))

        data = _base_data()
        data["training"]["model"] = "  "
        cases.append(("training.model vide", data))

        data = _base_data()
        data["training"]["epochs"] = 0
        cases.append(("training.epochs nul", data))

        data = _base_data()
        data["training"]["epochs"] = "100"
        cases.append(("training.epochs texte", data))

        data = _base_data()
        data["training"]["imgsz"] = 31
        cases.append(("training.imgsz trop petit", data))

        data = _base_data()
        data["training"]["batch"] = 0
        cases.append(("training.batch nul", data))

        data = _base_data()
        data["training"]["workers"] = -1
        cases.append(("training.workers négatif", data))

        data = _base_data()
        data["training"]["patience"] = -1
        cases.append(("training.patience négatif", data))

        data = _base_data()
        data["training"]["save_period"] = -2
        cases.append(("training.save_period invalide", data))

        data = _base_data()
        data["training"]["seed"] = 42.5
        cases.append(("training.seed flottant", data))

        data = _base_data()
        data["training"]["device"] = True
        cases.append(("training.device booléen", data))

        data = _base_data()
        data["training"]["device"] = -2
        cases.append(("training.device invalide", data))

        data = _base_data()
        data["training"]["optimizer"] = ""
        cases.append(("training.optimizer vide", data))

        data = _base_data()
        data["training"]["name"] = "../evasion"
        cases.append(("training.name chemin", data))

        data = _base_data()
        data["training"]["deterministic"] = "oui"
        cases.append(("training.deterministic non booléen", data))

        data = _base_data()
        data["training"]["resume_checkpoint"] = "last.pt"
        cases.append(("checkpoint sans resume", data))

        data = _base_data()
        data["training"]["resume"] = True
        data["training"]["resume_checkpoint"] = 123
        cases.append(("checkpoint non texte", data))

        data = _base_data()
        data["evaluation"]["inconnu"] = "x"
        cases.append(("clé evaluation inconnue", data))

        data = _base_data()
        del data["evaluation"]
        cases.append(("section evaluation absente", data))

        data = _base_data()
        data["evaluation"]["model"] = None
        cases.append(("evaluation.model null", data))

        data = _base_data()
        data["evaluation"]["split"] = "validation"
        cases.append(("evaluation.split invalide", data))

        data = _base_data()
        data["evaluation"]["imgsz"] = 16
        cases.append(("evaluation.imgsz trop petit", data))

        data = _base_data()
        data["evaluation"]["batch"] = 0
        cases.append(("evaluation.batch nul", data))

        data = _base_data()
        data["evaluation"]["conf"] = 1.2
        cases.append(("evaluation.conf hors bornes", data))

        data = _base_data()
        data["evaluation"]["iou"] = 0
        cases.append(("evaluation.iou nul", data))

        data = _base_data()
        data["evaluation"]["name"] = "../fuite"
        cases.append(("evaluation.name chemin", data))

        data = _base_data()
        data["evaluation"]["plots"] = "oui"
        cases.append(("evaluation.plots non booléen", data))

        data = _base_data()
        data["inference"]["inconnu"] = "x"
        cases.append(("clé inference inconnue", data))

        data = _base_data()
        del data["inference"]
        cases.append(("section inference absente", data))

        data = _base_data()
        data["inference"]["source"] = ""
        cases.append(("inference.source vide", data))

        data = _base_data()
        data["inference"]["max_det"] = 0
        cases.append(("inference.max_det nul", data))

        data = _base_data()
        data["inference"]["conf"] = -0.1
        cases.append(("inference.conf négatif", data))

        data = _base_data()
        data["inference"]["iou"] = 1.5
        cases.append(("inference.iou hors bornes", data))

        data = _base_data()
        data["inference"]["device"] = True
        cases.append(("inference.device booléen", data))

        data = _base_data()
        data["inference"]["name"] = "a/b"
        cases.append(("inference.name chemin", data))

        data = _base_data()
        data["inference"]["save"] = "oui"
        cases.append(("inference.save non booléen", data))

        data = _base_data()
        data["sensors"]["inconnu"] = "x"
        cases.append(("clé sensors inconnue", data))

        data = _base_data()
        del data["sensors"]["processed_dir"]
        cases.append(("chemin sensors obligatoire absent", data))

        data = _base_data()
        data["sensors"]["mlflow_tracking_uri"] = ""
        cases.append(("sensors.mlflow_tracking_uri vide", data))

        data = _base_data()
        data["sensors"]["mlflow_experiment"] = "  "
        cases.append(("sensors.mlflow_experiment vide", data))

        data = _base_data()
        data["sensors"]["baseline"]["name"] = "a/b"
        cases.append(("sensors.baseline.name chemin", data))

        data = _base_data()
        data["sensors"]["baseline"]["early_fraction"] = 0.0
        cases.append(("sensors.baseline.early_fraction nul", data))

        data = _base_data()
        data["sensors"]["baseline"]["late_fraction"] = 0.6
        cases.append(("sensors.baseline.late_fraction trop grand", data))

        data = _base_data()
        data["sensors"]["baseline"]["early_fraction"] = 0.5
        data["sensors"]["baseline"]["late_fraction"] = 0.5
        cases.append(("sensors.baseline fractions recouvrantes", data))

        data = _base_data()
        data["sensors"]["baseline"]["max_iter"] = 0
        cases.append(("sensors.baseline.max_iter nul", data))

        data = _base_data()
        data["sensors"]["shm"]["window_seconds"] = 0
        cases.append(("sensors.shm.window_seconds nul", data))

        data = _base_data()
        data["sensors"]["shm"]["overlap"] = 1.0
        cases.append(("sensors.shm.overlap hors bornes", data))

        data = _base_data()
        data["sensors"]["split"]["ratios"] = {"train": 0.7, "valid": 0.2}
        cases.append(("sensors.split.ratios incomplets", data))

        data = _base_data()
        data["sensors"]["split"]["seed"] = True
        cases.append(("sensors.split.seed booléen", data))

        data = _base_data()
        del data["sensors"]["sequence"]["architecture"]
        cases.append(("sensors.sequence.architecture absent", data))

        data = _base_data()
        data["sensors"]["sequence"]["architecture"] = "lstm"
        cases.append(("sensors.sequence.architecture inconnue", data))

        data = _base_data()
        data["sensors"]["sequence"]["name"] = "../fuite"
        cases.append(("sensors.sequence.name chemin", data))

        for key, invalid in (
            ("sequence_length", 1),
            ("stride", 0),
            ("hidden_size", 0),
            ("epochs", 0),
            ("batch_size", 0),
            ("early_stopping_patience", 0),
        ):
            data = _base_data()
            data["sensors"]["sequence"][key] = invalid
            cases.append((f"sensors.sequence.{key} invalide", data))

        for key, invalid in (
            ("learning_rate", 0),
            ("weight_decay", -0.1),
            ("feature_clip", 0),
            ("grad_clip", 0),
        ):
            data = _base_data()
            data["sensors"]["sequence"][key] = invalid
            cases.append((f"sensors.sequence.{key} invalide", data))

        data = _base_data()
        data["sensors"]["sequence"]["seed"] = True
        cases.append(("sensors.sequence.seed booléen", data))

        data = _base_data()
        data["sensors"]["sequence"]["device"] = "tpu"
        cases.append(("sensors.sequence.device inconnu", data))

        data = _base_data()
        data["sensors"]["sequence"]["clip_value"] = 10.0
        cases.append(("sensors.sequence.clip_value obsolète", data))

        for label, payload in cases:
            with self.subTest(label=label):
                errors = validate_params(payload)
                self.assertTrue(errors, f"Aucune erreur pour {label}")

                with tempfile.TemporaryDirectory() as tmp:
                    path = _write_yaml(Path(tmp) / "params.yaml", payload)
                    with self.assertRaises(ParamsError):
                        load_params(path)

    def test_load_params_errors_on_missing_file_and_bad_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                load_params(tmp_path / "absent.yaml")

            bad_yaml = tmp_path / "bad.yaml"
            bad_yaml.write_text("split: [train: 0.7\n", encoding="utf-8")
            with self.assertRaises(ParamsError):
                load_params(bad_yaml)

            empty = tmp_path / "empty.yaml"
            empty.write_text("", encoding="utf-8")
            with self.assertRaises(ParamsError):
                load_params(empty)

            list_payload = tmp_path / "list.yaml"
            list_payload.write_text("- a\n- b\n", encoding="utf-8")
            self.assertTrue(validate_params(["a", "b"]))
            with self.assertRaises(ParamsError):
                load_params(list_payload)


if __name__ == "__main__":
    unittest.main()
