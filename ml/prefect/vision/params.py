"""Chargement et validation de ``params.yaml`` pour le lanceur ``main.py``.

``params.yaml`` centralise les valeurs par défaut des commandes du pipeline
vision. Ce module :

- lit le fichier YAML ;
- refuse les clés inconnues ou manquantes, les mauvais types et les valeurs
  incohérentes (ratios, seuils, version historique ``v1``/``v2``, etc.) ;
- résout les chemins relatifs depuis le dossier contenant ``params.yaml`` ;
- fournit un accès typé et un rendu lisible pour ``main.py params show``.

Les modules métier gardent leurs propres valeurs par défaut : ``params.yaml``
ne fait que fournir les valeurs transmises par ``main.py``.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

SCHEMA_VERSION = 1
SPLIT_NAMES = ("train", "valid", "test")

TOP_LEVEL_KEYS = (
    "schema_version",
    "paths",
    "grouping",
    "split",
    "anomaly_detector",
    "audit",
    "review",
    "build_dataset",
    "experiments",
    "training",
    "evaluation",
    "inference",
    "sensors",
)

PATH_KEYS = (
    "dataset",
    "processed_vision",
    "manifest",
    "summary",
    "physical_groups",
    "grouping_decisions",
    "annotation_corrections",
    "near_duplicates",
    "anomaly_csv",
    "grouping_reports",
    "audit_reports",
    "review_reports",
)
OPTIONAL_PATH_KEYS = {
    "summary",
    "physical_groups",
    "grouping_decisions",
    "near_duplicates",
}

GROUPING_KEYS = ("near_duplicate_max_distance", "use_filename_heuristic")
SPLIT_KEYS = ("ratios", "seed", "restarts", "max_iterations")
ANOMALY_KEYS = (
    "min_area_ratio",
    "min_side_px",
    "max_aspect_ratio",
    "overlap_threshold",
    "duplicate_threshold",
)
AUDIT_KEYS = ("target_ratios",)
REVIEW_KEYS = ("create_correction_log",)
BUILD_KEYS = ("version", "output")
EXPERIMENTS_KEYS = (
    "tracking_dir",
    "mlflow_tracking_uri",
    "mlflow_experiment",
)
TRAINING_KEYS = (
    "data",
    "model",
    "epochs",
    "imgsz",
    "batch",
    "device",
    "workers",
    "patience",
    "seed",
    "deterministic",
    "amp",
    "cache",
    "optimizer",
    "pretrained",
    "plots",
    "save",
    "save_period",
    "verbose",
    "project",
    "name",
    "exist_ok",
    "resume",
    "resume_checkpoint",
)
TRAINING_PATH_KEYS = ("data", "project", "resume_checkpoint")
TRAINING_BOOL_KEYS = (
    "deterministic",
    "amp",
    "cache",
    "pretrained",
    "plots",
    "save",
    "verbose",
    "exist_ok",
    "resume",
)
EVALUATION_KEYS = (
    "data",
    "model",
    "split",
    "imgsz",
    "batch",
    "device",
    "workers",
    "conf",
    "iou",
    "plots",
    "save_json",
    "output_dir",
    "name",
    "exist_ok",
)
EVALUATION_PATH_KEYS = ("data", "model", "output_dir")
EVALUATION_BOOL_KEYS = ("plots", "save_json", "exist_ok")
INFERENCE_KEYS = (
    "model",
    "source",
    "imgsz",
    "conf",
    "iou",
    "device",
    "max_det",
    "save",
    "save_txt",
    "save_conf",
    "project",
    "name",
    "exist_ok",
)
INFERENCE_PATH_KEYS = ("model", "source", "project")
INFERENCE_BOOL_KEYS = ("save", "save_txt", "save_conf", "exist_ok")
SENSORS_KEYS = (
    "ae_features_dir",
    "ae_signals_dir",
    "shm_file",
    "processed_dir",
    "reports_dir",
    "tracking_dir",
    "mlflow_tracking_uri",
    "mlflow_experiment",
    "split",
    "baseline",
    "sequence",
    "shm",
)
SENSORS_SEQUENCE_KEYS = (
    "name",
    "architecture",
    "sequence_length",
    "stride",
    "hidden_size",
    "epochs",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "feature_clip",
    "grad_clip",
    "early_stopping_patience",
    "seed",
    "device",
)
SENSORS_SEQUENCE_INT_KEYS = (
    "sequence_length",
    "stride",
    "hidden_size",
    "epochs",
    "batch_size",
    "early_stopping_patience",
    "seed",
)
SENSORS_SEQUENCE_FLOAT_KEYS = (
    "learning_rate",
    "weight_decay",
    "feature_clip",
    "grad_clip",
)
SENSORS_PATH_KEYS = (
    "ae_features_dir",
    "ae_signals_dir",
    "shm_file",
    "processed_dir",
    "reports_dir",
    "tracking_dir",
)
SENSORS_SPLIT_KEYS = ("ratios", "seed")
SENSORS_BASELINE_KEYS = ("name", "early_fraction", "late_fraction", "max_iter")
SENSORS_SHM_KEYS = ("window_seconds", "overlap")
EVALUATION_SPLITS = ("train", "val", "test")

VERSION_PATTERN = re.compile(r"^v(\d+)$")


class ParamsError(ValueError):
    """Erreur de lecture ou de validation de ``params.yaml``."""


@dataclass(frozen=True)
class PipelineParams:
    source_path: Path
    base_dir: Path
    data: Mapping[str, Any]
    sha256: str

    def value(self, dotted_key: str) -> Any:
        node: Any = self.data
        for part in dotted_key.split("."):
            if not isinstance(node, Mapping) or part not in node:
                raise ParamsError(
                    f"Clé de paramètre introuvable : {dotted_key!r}"
                )
            node = node[part]
        return node

    def path(self, dotted_key: str) -> Path | None:
        raw = self.value(dotted_key)
        if raw is None:
            return None
        text = str(raw).strip()
        if not text or text.lower() in {"none", "null", "-"}:
            return None
        candidate = Path(text).expanduser()
        if not candidate.is_absolute():
            candidate = self.base_dir / candidate
        return candidate.resolve()

    def effective_data(self) -> dict[str, Any]:
        """Copie du paramètre avec les chemins résolus en chaînes POSIX."""
        data = _deep_copy(self.data)
        for key in PATH_KEYS:
            resolved = self.path(f"paths.{key}")
            data["paths"][key] = resolved.as_posix() if resolved else None
        output = self.path("build_dataset.output")
        data["build_dataset"]["output"] = output.as_posix() if output else None
        tracking_dir = self.path("experiments.tracking_dir")
        data["experiments"]["tracking_dir"] = (
            tracking_dir.as_posix() if tracking_dir else None
        )
        for key in TRAINING_PATH_KEYS:
            resolved = self.path(f"training.{key}")
            data["training"][key] = resolved.as_posix() if resolved else None
        for section, keys in (
            ("evaluation", EVALUATION_PATH_KEYS),
            ("inference", INFERENCE_PATH_KEYS),
            ("sensors", SENSORS_PATH_KEYS),
        ):
            for key in keys:
                resolved = self.path(f"{section}.{key}")
                data[section][key] = resolved.as_posix() if resolved else None
        return data


def _deep_copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _deep_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_deep_copy(item) for item in value]
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _check_mapping(
    value: Any,
    required_keys: tuple[str, ...],
    where: str,
    errors: list[str],
) -> Mapping[str, Any] | None:
    if not isinstance(value, Mapping):
        errors.append(f"{where} doit être un objet YAML (mapping).")
        return None
    keys = set(value.keys())
    expected = set(required_keys)
    missing = sorted(expected - keys)
    unknown = sorted(str(key) for key in keys - expected)
    if missing:
        errors.append(f"{where} : clé(s) manquante(s) : {', '.join(missing)}.")
    if unknown:
        errors.append(f"{where} : clé(s) inconnue(s) : {', '.join(unknown)}.")
    return value


def _check_ratio_map(
    value: Any,
    where: str,
    errors: list[str],
) -> None:
    if not isinstance(value, Mapping):
        errors.append(f"{where} doit être un objet YAML (mapping).")
        return
    keys = set(str(key) for key in value.keys())
    expected = set(SPLIT_NAMES)
    missing = sorted(expected - keys)
    unknown = sorted(keys - expected)
    if missing:
        errors.append(f"{where} : split(s) manquant(s) : {', '.join(missing)}.")
    if unknown:
        errors.append(f"{where} : split(s) inconnu(s) : {', '.join(unknown)}.")
    if missing or unknown:
        return
    total = 0.0
    for name in SPLIT_NAMES:
        raw = value.get(name)
        if not _is_number(raw):
            errors.append(f"{where}.{name} doit être un nombre.")
            continue
        number = float(raw)
        if number <= 0:
            errors.append(f"{where}.{name} doit être strictement positif.")
        total += number
    if all(_is_number(value.get(name)) for name in SPLIT_NAMES):
        if abs(total - 1.0) > 1e-6:
            errors.append(
                f"{where} : la somme des ratios doit valoir 1.0 (obtenu : {total})."
            )


def _check_path_value(
    value: Any,
    where: str,
    *,
    optional: bool,
    errors: list[str],
) -> None:
    if value is None:
        if not optional:
            errors.append(f"{where} est obligatoire.")
        return
    if not isinstance(value, str):
        errors.append(f"{where} doit être un chemin texte ou null.")
        return
    text = value.strip()
    if not text:
        if not optional:
            errors.append(f"{where} ne peut pas être vide.")
        return
    if text.lower() in {"none", "null", "-"} and not optional:
        errors.append(f"{where} est obligatoire.")


def validate_params(data: Any) -> list[str]:
    """Retourne la liste des erreurs de schéma/valeurs (vide si valide)."""
    errors: list[str] = []
    if not isinstance(data, Mapping):
        return ["Le fichier params.yaml doit contenir un objet YAML (mapping)."]

    _check_mapping(data, TOP_LEVEL_KEYS, "params", errors)
    if "schema_version" in data:
        version = data.get("schema_version")
        if not _is_int(version):
            errors.append("schema_version doit être un entier.")
        elif version != SCHEMA_VERSION:
            errors.append(
                f"schema_version non supportée : {version!r} "
                f"(attendu : {SCHEMA_VERSION})."
            )

    paths = data.get("paths")
    if paths is not None:
        mapping = _check_mapping(paths, PATH_KEYS, "paths", errors)
        if mapping is not None:
            for key in PATH_KEYS:
                if key in mapping:
                    _check_path_value(
                        mapping[key],
                        f"paths.{key}",
                        optional=key in OPTIONAL_PATH_KEYS,
                        errors=errors,
                    )

    grouping = data.get("grouping")
    if grouping is not None:
        mapping = _check_mapping(grouping, GROUPING_KEYS, "grouping", errors)
        if mapping is not None:
            if "near_duplicate_max_distance" in mapping:
                value = mapping["near_duplicate_max_distance"]
                if not _is_int(value) or value < 0:
                    errors.append(
                        "grouping.near_duplicate_max_distance doit être un "
                        "entier >= 0."
                    )
            if "use_filename_heuristic" in mapping:
                if not isinstance(mapping["use_filename_heuristic"], bool):
                    errors.append(
                        "grouping.use_filename_heuristic doit être un booléen."
                    )

    split = data.get("split")
    if split is not None:
        mapping = _check_mapping(split, SPLIT_KEYS, "split", errors)
        if mapping is not None:
            if "ratios" in mapping:
                _check_ratio_map(mapping["ratios"], "split.ratios", errors)
            if "seed" in mapping and not _is_int(mapping["seed"]):
                errors.append("split.seed doit être un entier.")
            if "restarts" in mapping:
                value = mapping["restarts"]
                if not _is_int(value) or value < 1:
                    errors.append("split.restarts doit être un entier >= 1.")
            if "max_iterations" in mapping:
                value = mapping["max_iterations"]
                if not _is_int(value) or value < 0:
                    errors.append("split.max_iterations doit être un entier >= 0.")

    anomaly = data.get("anomaly_detector")
    if anomaly is not None:
        mapping = _check_mapping(
            anomaly, ANOMALY_KEYS, "anomaly_detector", errors
        )
        if mapping is not None:
            numeric: dict[str, float] = {}
            for key in ("min_area_ratio", "min_side_px", "max_aspect_ratio",
                        "overlap_threshold", "duplicate_threshold"):
                if key in mapping:
                    raw = mapping[key]
                    if not _is_number(raw):
                        errors.append(f"anomaly_detector.{key} doit être un nombre.")
                    else:
                        numeric[key] = float(raw)
            if "min_area_ratio" in numeric:
                value = numeric["min_area_ratio"]
                if not (0 < value <= 1):
                    errors.append(
                        "anomaly_detector.min_area_ratio doit être dans ]0, 1]."
                    )
            if "min_side_px" in numeric and numeric["min_side_px"] <= 0:
                errors.append("anomaly_detector.min_side_px doit être > 0.")
            if "max_aspect_ratio" in numeric and numeric["max_aspect_ratio"] < 1:
                errors.append("anomaly_detector.max_aspect_ratio doit être >= 1.")
            for key in ("overlap_threshold", "duplicate_threshold"):
                if key in numeric and not (0 < numeric[key] <= 1):
                    errors.append(f"anomaly_detector.{key} doit être dans ]0, 1].")
            if (
                "overlap_threshold" in numeric
                and "duplicate_threshold" in numeric
                and numeric["duplicate_threshold"] < numeric["overlap_threshold"]
            ):
                errors.append(
                    "anomaly_detector.duplicate_threshold doit être >= "
                    "anomaly_detector.overlap_threshold."
                )

    audit = data.get("audit")
    if audit is not None:
        mapping = _check_mapping(audit, AUDIT_KEYS, "audit", errors)
        if mapping is not None and "target_ratios" in mapping:
            _check_ratio_map(
                mapping["target_ratios"], "audit.target_ratios", errors
            )

    review = data.get("review")
    if review is not None:
        mapping = _check_mapping(review, REVIEW_KEYS, "review", errors)
        if mapping is not None and "create_correction_log" in mapping:
            if not isinstance(mapping["create_correction_log"], bool):
                errors.append(
                    "review.create_correction_log doit être un booléen."
                )

    build = data.get("build_dataset")
    if build is not None:
        mapping = _check_mapping(build, BUILD_KEYS, "build_dataset", errors)
        if mapping is not None:
            version = mapping.get("version")
            output = mapping.get("output")
            if version is not None:
                if not isinstance(version, str) or not VERSION_PATTERN.match(
                    version.strip()
                ):
                    errors.append(
                        "build_dataset.version doit être null ou au format "
                        "v3, v4, ..."
                    )
                else:
                    number = int(VERSION_PATTERN.match(version.strip()).group(1))  # type: ignore[union-attr]
                    if number < 3:
                        errors.append(
                            f"build_dataset.version : v{number} est historique "
                            "et immuable (v1 et v2 sont refusées)."
                        )
            if output is not None:
                if not isinstance(output, str) or not output.strip():
                    errors.append(
                        "build_dataset.output doit être null ou un chemin texte."
                    )
            if version is not None and output is not None:
                errors.append(
                    "build_dataset.version et build_dataset.output ne peuvent "
                    "pas être définis tous les deux."
                )

    experiments = data.get("experiments")
    if experiments is not None:
        mapping = _check_mapping(
            experiments, EXPERIMENTS_KEYS, "experiments", errors
        )
        if mapping is not None:
            if "tracking_dir" in mapping:
                _check_path_value(
                    mapping["tracking_dir"],
                    "experiments.tracking_dir",
                    optional=False,
                    errors=errors,
                )
            if "mlflow_tracking_uri" in mapping:
                uri = mapping["mlflow_tracking_uri"]
                if uri is not None:
                    if not isinstance(uri, str) or not uri.strip():
                        errors.append(
                            "experiments.mlflow_tracking_uri doit être null "
                            "ou une URI non vide."
                        )
            if "mlflow_experiment" in mapping:
                name = mapping["mlflow_experiment"]
                if not isinstance(name, str) or not name.strip():
                    errors.append(
                        "experiments.mlflow_experiment doit être un nom non vide."
                    )

    training = data.get("training")
    if training is not None:
        mapping = _check_mapping(training, TRAINING_KEYS, "training", errors)
        if mapping is not None:
            for key in TRAINING_PATH_KEYS:
                if key not in mapping:
                    continue
                _check_path_value(
                    mapping[key],
                    f"training.{key}",
                    optional=key == "resume_checkpoint",
                    errors=errors,
                )
            for key in ("model", "optimizer"):
                if key not in mapping:
                    continue
                value = mapping[key]
                if not isinstance(value, str) or not value.strip():
                    errors.append(
                        f"training.{key} doit être un texte non vide."
                    )
            if "device" in mapping:
                device = mapping["device"]
                if isinstance(device, bool) or not isinstance(
                    device, (str, int)
                ):
                    errors.append(
                        "training.device doit être un texte ou un entier."
                    )
                elif isinstance(device, str) and not device.strip():
                    errors.append("training.device ne peut pas être vide.")
                elif isinstance(device, int) and device < -1:
                    errors.append("training.device doit être >= -1.")
            for key, minimum in (
                ("epochs", 1),
                ("imgsz", 32),
                ("batch", 1),
                ("workers", 0),
                ("patience", 0),
                ("save_period", -1),
            ):
                if key not in mapping:
                    continue
                value = mapping[key]
                if not _is_int(value) or value < minimum:
                    errors.append(
                        f"training.{key} doit être un entier >= {minimum}."
                    )
            if "seed" in mapping and not _is_int(mapping["seed"]):
                errors.append("training.seed doit être un entier.")
            if "name" in mapping:
                name = mapping["name"]
                if not isinstance(name, str) or not name.strip():
                    errors.append("training.name doit être un texte non vide.")
                elif (
                    "/" in name
                    or "\\" in name
                    or name.strip() in {".", ".."}
                ):
                    errors.append(
                        "training.name ne doit pas contenir de séparateur "
                        "de chemin ni '..'."
                    )
            for key in TRAINING_BOOL_KEYS:
                if key in mapping and not isinstance(mapping[key], bool):
                    errors.append(f"training.{key} doit être un booléen.")
            if (
                mapping.get("resume_checkpoint") is not None
                and mapping.get("resume") is False
            ):
                errors.append(
                    "training.resume_checkpoint exige training.resume=true."
                )

    evaluation = data.get("evaluation")
    if evaluation is not None:
        mapping = _check_mapping(
            evaluation, EVALUATION_KEYS, "evaluation", errors
        )
        if mapping is not None:
            for key in EVALUATION_PATH_KEYS:
                if key not in mapping:
                    continue
                _check_path_value(
                    mapping[key],
                    f"evaluation.{key}",
                    optional=False,
                    errors=errors,
                )
            if "split" in mapping:
                split = mapping["split"]
                if not isinstance(split, str) or split not in EVALUATION_SPLITS:
                    errors.append(
                        "evaluation.split doit être l'un de : "
                        + ", ".join(EVALUATION_SPLITS)
                        + "."
                    )
            if "device" in mapping:
                device = mapping["device"]
                if isinstance(device, bool) or not isinstance(
                    device, (str, int)
                ):
                    errors.append(
                        "evaluation.device doit être un texte ou un entier."
                    )
                elif isinstance(device, str) and not device.strip():
                    errors.append("evaluation.device ne peut pas être vide.")
                elif isinstance(device, int) and device < -1:
                    errors.append("evaluation.device doit être >= -1.")
            for key, minimum in (("imgsz", 32), ("batch", 1), ("workers", 0)):
                if key not in mapping:
                    continue
                value = mapping[key]
                if not _is_int(value) or value < minimum:
                    errors.append(
                        f"evaluation.{key} doit être un entier >= {minimum}."
                    )
            if "conf" in mapping:
                conf = mapping["conf"]
                if not _is_number(conf) or not (0 <= float(conf) <= 1):
                    errors.append(
                        "evaluation.conf doit être un nombre dans [0, 1]."
                    )
            if "iou" in mapping:
                iou = mapping["iou"]
                if not _is_number(iou) or not (0 < float(iou) <= 1):
                    errors.append(
                        "evaluation.iou doit être un nombre dans ]0, 1]."
                    )
            if "name" in mapping:
                name = mapping["name"]
                if not isinstance(name, str) or not name.strip():
                    errors.append("evaluation.name doit être un texte non vide.")
                elif (
                    "/" in name
                    or "\\" in name
                    or name.strip() in {".", ".."}
                ):
                    errors.append(
                        "evaluation.name ne doit pas contenir de séparateur "
                        "de chemin ni '..'."
                    )
            for key in EVALUATION_BOOL_KEYS:
                if key in mapping and not isinstance(mapping[key], bool):
                    errors.append(f"evaluation.{key} doit être un booléen.")

    inference = data.get("inference")
    if inference is not None:
        mapping = _check_mapping(
            inference, INFERENCE_KEYS, "inference", errors
        )
        if mapping is not None:
            for key in INFERENCE_PATH_KEYS:
                if key not in mapping:
                    continue
                _check_path_value(
                    mapping[key],
                    f"inference.{key}",
                    optional=False,
                    errors=errors,
                )
            if "device" in mapping:
                device = mapping["device"]
                if isinstance(device, bool) or not isinstance(
                    device, (str, int)
                ):
                    errors.append(
                        "inference.device doit être un texte ou un entier."
                    )
                elif isinstance(device, str) and not device.strip():
                    errors.append("inference.device ne peut pas être vide.")
                elif isinstance(device, int) and device < -1:
                    errors.append("inference.device doit être >= -1.")
            for key, minimum in (("imgsz", 32), ("max_det", 1)):
                if key not in mapping:
                    continue
                value = mapping[key]
                if not _is_int(value) or value < minimum:
                    errors.append(
                        f"inference.{key} doit être un entier >= {minimum}."
                    )
            if "conf" in mapping:
                conf = mapping["conf"]
                if not _is_number(conf) or not (0 <= float(conf) <= 1):
                    errors.append(
                        "inference.conf doit être un nombre dans [0, 1]."
                    )
            if "iou" in mapping:
                iou = mapping["iou"]
                if not _is_number(iou) or not (0 < float(iou) <= 1):
                    errors.append(
                        "inference.iou doit être un nombre dans ]0, 1]."
                    )
            if "name" in mapping:
                name = mapping["name"]
                if not isinstance(name, str) or not name.strip():
                    errors.append("inference.name doit être un texte non vide.")
                elif (
                    "/" in name
                    or "\\" in name
                    or name.strip() in {".", ".."}
                ):
                    errors.append(
                        "inference.name ne doit pas contenir de séparateur "
                        "de chemin ni '..'."
                    )
            for key in INFERENCE_BOOL_KEYS:
                if key in mapping and not isinstance(mapping[key], bool):
                    errors.append(f"inference.{key} doit être un booléen.")

    sensors = data.get("sensors")
    if sensors is not None:
        mapping = _check_mapping(sensors, SENSORS_KEYS, "sensors", errors)
        if mapping is not None:
            for key in SENSORS_PATH_KEYS:
                if key not in mapping:
                    continue
                _check_path_value(
                    mapping[key],
                    f"sensors.{key}",
                    optional=False,
                    errors=errors,
                )
            if "mlflow_tracking_uri" in mapping:
                uri = mapping["mlflow_tracking_uri"]
                if uri is not None:
                    if not isinstance(uri, str) or not uri.strip():
                        errors.append(
                            "sensors.mlflow_tracking_uri doit être null "
                            "ou une URI non vide."
                        )
            if "mlflow_experiment" in mapping:
                name = mapping["mlflow_experiment"]
                if not isinstance(name, str) or not name.strip():
                    errors.append(
                        "sensors.mlflow_experiment doit être un nom non vide."
                    )
            split = mapping.get("split")
            if split is not None:
                split_mapping = _check_mapping(
                    split, SENSORS_SPLIT_KEYS, "sensors.split", errors
                )
                if split_mapping is not None:
                    if "ratios" in split_mapping:
                        _check_ratio_map(
                            split_mapping["ratios"],
                            "sensors.split.ratios",
                            errors,
                        )
                    if "seed" in split_mapping and not _is_int(
                        split_mapping["seed"]
                    ):
                        errors.append("sensors.split.seed doit être un entier.")
            baseline = mapping.get("baseline")
            if baseline is not None:
                baseline_mapping = _check_mapping(
                    baseline,
                    SENSORS_BASELINE_KEYS,
                    "sensors.baseline",
                    errors,
                )
                if baseline_mapping is not None:
                    if "name" in baseline_mapping:
                        name = baseline_mapping["name"]
                        if not isinstance(name, str) or not name.strip():
                            errors.append(
                                "sensors.baseline.name doit être un texte non vide."
                            )
                        elif (
                            "/" in name
                            or "\\" in name
                            or name.strip() in {".", ".."}
                        ):
                            errors.append(
                                "sensors.baseline.name ne doit pas contenir de "
                                "séparateur de chemin ni '..'."
                            )
                    values: dict[str, float] = {}
                    for key in ("early_fraction", "late_fraction"):
                        if key not in baseline_mapping:
                            continue
                        raw = baseline_mapping[key]
                        if not _is_number(raw):
                            errors.append(f"sensors.baseline.{key} doit être un nombre.")
                        elif not (0 < float(raw) <= 0.5):
                            errors.append(
                                f"sensors.baseline.{key} doit être dans ]0, 0.5]."
                            )
                        else:
                            values[key] = float(raw)
                    if (
                        "early_fraction" in values
                        and "late_fraction" in values
                        and values["early_fraction"] + values["late_fraction"] >= 1
                    ):
                        errors.append(
                            "sensors.baseline : early_fraction + late_fraction "
                            "doit être < 1."
                        )
                    if "max_iter" in baseline_mapping:
                        value = baseline_mapping["max_iter"]
                        if not _is_int(value) or value < 1:
                            errors.append(
                                "sensors.baseline.max_iter doit être un entier >= 1."
                            )
            sequence = mapping.get("sequence")
            if sequence is not None:
                sequence_mapping = _check_mapping(
                    sequence, SENSORS_SEQUENCE_KEYS, "sensors.sequence", errors
                )
                if sequence_mapping is not None:
                    if "name" in sequence_mapping:
                        seq_name = sequence_mapping["name"]
                        if not isinstance(seq_name, str) or not seq_name.strip():
                            errors.append(
                                "sensors.sequence.name doit être un texte non vide."
                            )
                        elif (
                            "/" in seq_name
                            or "\\" in seq_name
                            or seq_name.strip() in {".", ".."}
                        ):
                            errors.append(
                                "sensors.sequence.name ne doit pas contenir de "
                                "séparateur de chemin ni '..'."
                            )
                    if "architecture" in sequence_mapping:
                        allowed = ("cnn1d", "gru")
                        value = sequence_mapping["architecture"]
                        if not isinstance(value, str) or value not in allowed:
                            errors.append(
                                "sensors.sequence.architecture doit être "
                                "cnn1d ou gru."
                            )
                    for key in SENSORS_SEQUENCE_INT_KEYS:
                        if key not in sequence_mapping:
                            continue
                        value = sequence_mapping[key]
                        if not _is_int(value) or value < 1:
                            errors.append(
                                f"sensors.sequence.{key} doit être un entier >= 1."
                            )
                    for key in SENSORS_SEQUENCE_FLOAT_KEYS:
                        if key not in sequence_mapping:
                            continue
                        value = sequence_mapping[key]
                        if not _is_number(value) or float(value) < 0:
                            errors.append(
                                f"sensors.sequence.{key} doit être un nombre >= 0."
                            )
                        elif key in ("learning_rate", "feature_clip", "grad_clip") and float(
                            value
                        ) <= 0:
                            errors.append(
                                f"sensors.sequence.{key} doit être > 0."
                            )
                    if "sequence_length" in sequence_mapping and _is_int(
                        sequence_mapping["sequence_length"]
                    ):
                        if sequence_mapping["sequence_length"] < 2:
                            errors.append(
                                "sensors.sequence.sequence_length doit être >= 2."
                            )
                    if "device" in sequence_mapping:
                        value = sequence_mapping["device"]
                        if not isinstance(value, str) or value not in (
                            "cpu",
                            "auto",
                            "cuda",
                        ):
                            errors.append(
                                "sensors.sequence.device doit être cpu, auto ou cuda."
                            )
            shm = mapping.get("shm")
            if shm is not None:
                shm_mapping = _check_mapping(
                    shm, SENSORS_SHM_KEYS, "sensors.shm", errors
                )
                if shm_mapping is not None:
                    if "window_seconds" in shm_mapping:
                        value = shm_mapping["window_seconds"]
                        if not _is_number(value) or float(value) <= 0:
                            errors.append(
                                "sensors.shm.window_seconds doit être un nombre > 0."
                            )
                    if "overlap" in shm_mapping:
                        value = shm_mapping["overlap"]
                        if not _is_number(value) or not (0 <= float(value) < 1):
                            errors.append(
                                "sensors.shm.overlap doit être un nombre dans [0, 1[."
                            )
    return errors


def load_params(path: str | Path) -> PipelineParams:
    """Charge et valide un fichier ``params.yaml``."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Fichier de paramètres introuvable : {source}")
    raw_text = source.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ParamsError(f"YAML invalide dans {source} : {exc}") from exc
    errors = validate_params(data)
    if errors:
        details = "\n".join(f"  - {error}" for error in errors)
        raise ParamsError(
            f"Paramètres invalides dans {source} :\n{details}"
        )
    return PipelineParams(
        source_path=source,
        base_dir=source.parent,
        data=data,
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )


def format_params(params: PipelineParams) -> str:
    """Rendu YAML lisible des paramètres effectifs résolus."""
    return yaml.safe_dump(
        params.effective_data(),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    ).rstrip()
