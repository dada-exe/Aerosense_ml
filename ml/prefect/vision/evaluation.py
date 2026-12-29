"""Configuration, planification et exécution de l'évaluation YOLO.

L'évaluation est séparée de l'entraînement : elle charge un modèle entraîné
(``best.pt`` ou ``last.pt``), valide le split gelé demandé (``test`` par
défaut) et écrit un rapport JSON reproductible dans ``evaluation.output_dir``
sans modifier le dataset ni les poids.

Comme pour l'entraînement, la planification (``plan_evaluation``) ne lance
aucun calcul et n'écrit rien. L'exécution réelle (``execute_evaluation``)
importe ``ultralytics`` uniquement à ce moment-là ; un évaluateur injectable
permet de tester le module sans GPU.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

from ml.prefect.vision.params import (
    EVALUATION_BOOL_KEYS,
    EVALUATION_PATH_KEYS,
    EVALUATION_SPLITS,
    PipelineParams,
)

BOOL_KEYS = EVALUATION_BOOL_KEYS
PATH_KEYS = EVALUATION_PATH_KEYS


class EvaluationError(RuntimeError):
    """Erreur de configuration, de planification ou d'évaluation YOLO."""


@dataclass(frozen=True)
class EvaluationConfig:
    data_yaml: Path
    model: Path
    split: str
    imgsz: int
    batch: int
    device: str | int
    workers: int
    conf: float
    iou: float
    plots: bool
    save_json: bool
    output_dir: Path
    name: str
    exist_ok: bool


@dataclass(frozen=True)
class EvaluationPlan:
    config: EvaluationConfig
    report_path: Path
    model_sha256: str
    warnings: tuple[str, ...] = ()


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_override_path(value: str | Path, cwd: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = cwd / path
    return path.resolve()


def _valid_name(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value.strip())
        and "/" not in value
        and "\\" not in value
        and value.strip() not in {".", ".."}
    )


def _valid_device(device: Any) -> bool:
    if isinstance(device, bool) or not isinstance(device, (str, int)):
        return False
    if isinstance(device, str):
        return bool(device.strip())
    return device >= -1


def _ratio_value(value: Any) -> Any:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return value


def validate_evaluation_config(config: EvaluationConfig) -> list[str]:
    """Retourne les erreurs de cohérence de la configuration d'évaluation."""
    errors: list[str] = []
    for key in ("data_yaml", "model", "output_dir"):
        if not isinstance(getattr(config, key), Path):
            errors.append(f"evaluation.{key} est obligatoire.")
    if config.split not in EVALUATION_SPLITS:
        errors.append(
            "evaluation.split doit être l'un de : "
            + ", ".join(EVALUATION_SPLITS)
            + "."
        )
    if (
        not isinstance(config.imgsz, int)
        or isinstance(config.imgsz, bool)
        or config.imgsz < 32
    ):
        errors.append("evaluation.imgsz doit être un entier >= 32.")
    if (
        not isinstance(config.batch, int)
        or isinstance(config.batch, bool)
        or config.batch < 1
    ):
        errors.append("evaluation.batch doit être un entier >= 1.")
    if (
        not isinstance(config.workers, int)
        or isinstance(config.workers, bool)
        or config.workers < 0
    ):
        errors.append("evaluation.workers doit être un entier >= 0.")
    if not _valid_device(config.device):
        errors.append("evaluation.device doit être un texte non vide ou un entier >= -1.")
    for key, low, high, low_inclusive in (
        ("conf", 0.0, 1.0, True),
        ("iou", 0.0, 1.0, False),
    ):
        value = getattr(config, key)
        okay = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and (low <= float(value) <= high if low_inclusive else low < float(value) <= high)
        )
        if not okay:
            bracket = "[0, 1]" if low_inclusive else "]0, 1]"
            errors.append(f"evaluation.{key} doit être un nombre dans {bracket}.")
    for key in BOOL_KEYS:
        if not isinstance(getattr(config, key), bool):
            errors.append(f"evaluation.{key} doit être un booléen.")
    if not _valid_name(config.name):
        errors.append(
            "evaluation.name ne doit pas contenir de séparateur de chemin ni '..'."
        )
    return errors


def evaluation_config_from_params(
    params: PipelineParams,
    *,
    overrides: Mapping[str, Any] | None = None,
    cwd: str | Path | None = None,
) -> EvaluationConfig:
    """Construit la configuration depuis ``params.evaluation``.

    Les surcharges non nulles (options CLI) ont priorité ; les chemins
    surchargés sont résolus depuis ``cwd``.
    """
    base = Path(cwd).expanduser().resolve() if cwd else Path.cwd().resolve()
    raw_overrides = {
        key: value
        for key, value in dict(overrides or {}).items()
        if value is not None
    }

    def pick(key: str) -> Any:
        if key in raw_overrides:
            return raw_overrides[key]
        return params.value(f"evaluation.{key}")

    def pick_path(key: str) -> Path:
        if key in raw_overrides:
            return _resolve_override_path(raw_overrides[key], base)
        resolved = params.path(f"evaluation.{key}")
        if resolved is None:
            raise EvaluationError(f"evaluation.{key} est obligatoire.")
        return resolved

    config = EvaluationConfig(
        data_yaml=pick_path("data"),
        model=pick_path("model"),
        split=pick("split"),
        imgsz=pick("imgsz"),
        batch=pick("batch"),
        device=pick("device"),
        workers=pick("workers"),
        conf=_ratio_value(pick("conf")),
        iou=_ratio_value(pick("iou")),
        plots=pick("plots"),
        save_json=pick("save_json"),
        output_dir=pick_path("output_dir"),
        name=pick("name"),
        exist_ok=pick("exist_ok"),
    )
    errors = validate_evaluation_config(config)
    if errors:
        details = "\n".join(f"  - {error}" for error in errors)
        raise EvaluationError(
            f"Configuration d'évaluation invalide :\n{details}"
        )
    return config


def _split_images_directory(data_yaml: Path, split: str) -> Path:
    try:
        content = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise EvaluationError(
            f"Fichier data.yaml illisible : {data_yaml} ({exc})"
        ) from exc
    if not isinstance(content, Mapping):
        raise EvaluationError(
            f"Fichier data.yaml invalide (mapping attendu) : {data_yaml}"
        )
    raw_split = content.get(split)
    if not isinstance(raw_split, str) or not raw_split.strip():
        raise EvaluationError(
            f"Split '{split}' introuvable dans {data_yaml}."
        )
    raw_base = content.get("path")
    if isinstance(raw_base, str) and raw_base.strip():
        base = Path(raw_base.strip()).expanduser()
        if not base.is_absolute():
            base = data_yaml.parent / base
    else:
        base = data_yaml.parent
    split_path = Path(raw_split.strip()).expanduser()
    if not split_path.is_absolute():
        split_path = base / split_path
    return split_path.resolve()


def _next_report_path(output_dir: Path, name: str) -> Path:
    candidate = output_dir / f"{name}.json"
    if not candidate.exists():
        return candidate
    for index in range(2, 10000):
        alternative = output_dir / f"{name}-{index}.json"
        if not alternative.exists():
            return alternative
    raise EvaluationError(
        f"Impossible de trouver un nom de rapport disponible dans {output_dir}."
    )


def plan_evaluation(
    params: PipelineParams,
    *,
    overrides: Mapping[str, Any] | None = None,
    cwd: str | Path | None = None,
) -> EvaluationPlan:
    """Valide les entrées et calcule le plan d'évaluation sans lancer YOLO."""
    config = evaluation_config_from_params(
        params, overrides=overrides, cwd=cwd
    )
    if not config.data_yaml.is_file():
        raise EvaluationError(
            f"Fichier data.yaml introuvable : {config.data_yaml}"
        )
    if not config.model.is_file():
        raise EvaluationError(
            f"Modèle entraîné introuvable : {config.model}"
        )
    split_dir = _split_images_directory(config.data_yaml, config.split)
    if not split_dir.is_dir():
        raise EvaluationError(
            f"Dossier d'images du split '{config.split}' introuvable : "
            f"{split_dir}"
        )
    if config.output_dir.exists() and not config.output_dir.is_dir():
        raise EvaluationError(
            f"evaluation.output_dir n'est pas un dossier : {config.output_dir}"
        )

    warnings: list[str] = []
    if config.exist_ok:
        report_path = config.output_dir / f"{config.name}.json"
        if report_path.exists():
            warnings.append(
                f"exist_ok=true : le rapport existant sera réutilisé "
                f"({report_path.name}) et pourra être écrasé."
            )
    else:
        report_path = _next_report_path(config.output_dir, config.name)
    return EvaluationPlan(
        config=config,
        report_path=report_path,
        model_sha256=_sha256_file(config.model),
        warnings=tuple(warnings),
    )


def build_eval_kwargs(config: EvaluationConfig) -> dict[str, Any]:
    """Arguments transmis à ``YOLO(...).val(...)``."""
    return {
        "data": str(config.data_yaml),
        "split": config.split,
        "imgsz": config.imgsz,
        "batch": config.batch,
        "device": config.device,
        "workers": config.workers,
        "conf": config.conf,
        "iou": config.iou,
        "plots": config.plots,
        "save_json": config.save_json,
        "project": str(config.output_dir),
        "name": config.name,
        "exist_ok": config.exist_ok,
    }


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:
            pass
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return number


def evaluate_with_ultralytics(
    model_path: Path, kwargs: dict[str, Any]
) -> Mapping[str, Any]:
    try:
        from ultralytics import YOLO
    except Exception as exc:  # pragma: no cover - dépend de l'environnement
        raise EvaluationError(
            f"Le paquet ultralytics est requis pour l'évaluation : {exc}"
        ) from exc
    try:
        model = YOLO(str(model_path))
        metrics = model.val(**kwargs)
    except Exception as exc:
        raise EvaluationError(
            f"Échec de l'évaluation YOLO : {type(exc).__name__}: {exc}"
        ) from exc
    results = getattr(metrics, "results_dict", None)
    if not isinstance(results, Mapping):
        results = {}
    speed = getattr(metrics, "speed", None)
    validator = getattr(model, "validator", None)
    save_dir = getattr(validator, "save_dir", None)
    return {
        "metrics": dict(results),
        "speed": dict(speed) if isinstance(speed, Mapping) else {},
        "save_dir": str(save_dir) if save_dir else None,
    }


def evaluation_config_dict(config: EvaluationConfig) -> dict[str, Any]:
    return {
        "data": config.data_yaml.as_posix(),
        "model": config.model.as_posix(),
        "split": config.split,
        "imgsz": config.imgsz,
        "batch": config.batch,
        "device": config.device,
        "workers": config.workers,
        "conf": config.conf,
        "iou": config.iou,
        "plots": config.plots,
        "save_json": config.save_json,
        "output_dir": config.output_dir.as_posix(),
        "name": config.name,
        "exist_ok": config.exist_ok,
    }


def execute_evaluation(
    plan: EvaluationPlan,
    *,
    evaluator: Callable[[Path, dict[str, Any]], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Exécute le plan d'évaluation, écrit le rapport JSON et le retourne.

    ``evaluator`` permet d'injecter une fonction de test à la place
    d'Ultralytics ; elle reçoit le chemin du modèle et les kwargs de
    validation et retourne un mapping (``metrics``, ``speed``, ``save_dir``).
    """
    config = plan.config
    if not config.data_yaml.is_file():
        raise EvaluationError(
            f"Fichier data.yaml introuvable : {config.data_yaml}"
        )
    if not config.model.is_file():
        raise EvaluationError(
            f"Modèle entraîné introuvable : {config.model}"
        )
    try:
        raw_result = (
            evaluator(config.model, build_eval_kwargs(config))
            if evaluator is not None
            else evaluate_with_ultralytics(
                config.model, build_eval_kwargs(config)
            )
        )
    except EvaluationError:
        raise
    except Exception as exc:
        raise EvaluationError(
            f"Échec de l'évaluation : {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(raw_result, Mapping):
        raise EvaluationError(
            "L'évaluateur doit retourner un mapping de métriques."
        )

    metrics = raw_result.get("metrics")
    if not isinstance(metrics, Mapping):
        metrics = {}
    speed = raw_result.get("speed")
    if not isinstance(speed, Mapping):
        speed = {}
    save_dir = raw_result.get("save_dir")
    report = {
        "schema_version": "1.0",
        "type": "evaluation",
        "created_at": _utc_now(),
        "config": evaluation_config_dict(config),
        "report_file": plan.report_path.as_posix(),
        "model": {
            "path": config.model.as_posix(),
            "sha256": plan.model_sha256,
        },
        "data": {
            "yaml": config.data_yaml.as_posix(),
            "sha256": _sha256_file(config.data_yaml),
            "split": config.split,
        },
        "save_dir": str(save_dir) if save_dir else None,
        "metrics": _jsonable(dict(metrics)),
        "speed": _jsonable(dict(speed)),
        "warnings": list(plan.warnings),
    }
    try:
        plan.report_path.parent.mkdir(parents=True, exist_ok=True)
        plan.report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise EvaluationError(
            f"Impossible d'écrire le rapport d'évaluation "
            f"{plan.report_path} : {exc}"
        ) from exc
    return report


def _format_metric_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def format_evaluation_plan(plan: EvaluationPlan) -> str:
    config = plan.config
    lines = [
        "=" * 68,
        "ÉVALUATION YOLO - AEROSENSE ML",
        "=" * 68,
        f"Dataset        : {config.data_yaml}",
        f"Split évalué   : {config.split}",
        f"Modèle         : {config.model}",
        f"Empreinte      : sha256={plan.model_sha256}",
        f"Rapport cible  : {plan.report_path}",
        f"Sortie         : {config.output_dir}",
        f"Image          : {config.imgsz} x {config.imgsz}",
        f"Batch          : {config.batch}",
        f"Device         : {config.device}",
        f"Workers        : {config.workers}",
        f"Confiance      : {config.conf}",
        f"IoU            : {config.iou}",
        f"Plots          : {config.plots}",
        f"JSON COCO      : {config.save_json}",
        f"Nom            : {config.name}",
        f"exist_ok       : {config.exist_ok}",
        "Exécution      : planification seule (utiliser --execute pour évaluer)",
    ]
    for warning in plan.warnings:
        lines.append(f"AVERTISSEMENT  : {warning}")
    return "\n".join(lines)


def format_evaluation_report(report: Mapping[str, Any]) -> str:
    lines = [
        "=" * 68,
        "RAPPORT D'ÉVALUATION - AEROSENSE ML",
        "=" * 68,
        f"Fichier        : {report.get('report_file')}",
        f"Split          : {(report.get('data') or {}).get('split')}",
        f"Modèle         : {(report.get('model') or {}).get('path')}",
    ]
    save_dir = report.get("save_dir")
    if save_dir:
        lines.append(f"Dossier sortie : {save_dir}")
    metrics = report.get("metrics") or {}
    if isinstance(metrics, Mapping) and metrics:
        lines.append("Métriques :")
        for key in sorted(metrics):
            lines.append(f"  {key:<24} {_format_metric_value(metrics[key])}")
    else:
        lines.append("Métriques      : aucune métrique retournée")
    speed = report.get("speed") or {}
    if isinstance(speed, Mapping) and speed:
        lines.append("Vitesses (ms) :")
        for key in sorted(speed):
            lines.append(f"  {key:<24} {_format_metric_value(speed[key])}")
    return "\n".join(lines)


__all__ = [
    "EvaluationConfig",
    "EvaluationError",
    "EvaluationPlan",
    "build_eval_kwargs",
    "evaluate_with_ultralytics",
    "evaluation_config_dict",
    "evaluation_config_from_params",
    "execute_evaluation",
    "format_evaluation_plan",
    "format_evaluation_report",
    "plan_evaluation",
    "validate_evaluation_config",
]
