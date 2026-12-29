"""Configuration, planification et exécution de l'inférence YOLO.

L'inférence est séparée de l'entraînement et de l'évaluation : elle charge un
modèle entraîné, applique ``YOLO.predict`` à une image ou un dossier source et
écrit un rapport JSON de prédictions (classes, confiances, boîtes) dans
``inference.project/<name>/predictions.json``.

Par défaut, la commande reste en mode planification ; ``execute_inference``
n'importe Ultralytics qu'à l'exécution réelle et accepte un moteur injectable
pour les tests sans GPU.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ml.prefect.vision.params import (
    INFERENCE_BOOL_KEYS,
    INFERENCE_PATH_KEYS,
    PipelineParams,
)

BOOL_KEYS = INFERENCE_BOOL_KEYS
PATH_KEYS = INFERENCE_PATH_KEYS


class InferenceError(RuntimeError):
    """Erreur de configuration, de planification ou d'inférence YOLO."""


class InferenceUnavailableError(InferenceError):
    """Le moteur d'inférence (Ultralytics) n'est pas installé."""


@dataclass(frozen=True)
class InferenceConfig:
    model: Path
    source: Path
    imgsz: int
    conf: float
    iou: float
    device: str | int
    max_det: int
    save: bool
    save_txt: bool
    save_conf: bool
    project: Path
    name: str
    exist_ok: bool


@dataclass(frozen=True)
class InferencePlan:
    config: InferenceConfig
    output_dir: Path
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


def validate_inference_config(config: InferenceConfig) -> list[str]:
    """Retourne les erreurs de cohérence de la configuration d'inférence."""
    errors: list[str] = []
    for key in ("model", "source", "project"):
        if not isinstance(getattr(config, key), Path):
            errors.append(f"inference.{key} est obligatoire.")
    if (
        not isinstance(config.imgsz, int)
        or isinstance(config.imgsz, bool)
        or config.imgsz < 32
    ):
        errors.append("inference.imgsz doit être un entier >= 32.")
    if (
        not isinstance(config.max_det, int)
        or isinstance(config.max_det, bool)
        or config.max_det < 1
    ):
        errors.append("inference.max_det doit être un entier >= 1.")
    if not _valid_device(config.device):
        errors.append("inference.device doit être un texte non vide ou un entier >= -1.")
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
            errors.append(f"inference.{key} doit être un nombre dans {bracket}.")
    for key in BOOL_KEYS:
        if not isinstance(getattr(config, key), bool):
            errors.append(f"inference.{key} doit être un booléen.")
    if not _valid_name(config.name):
        errors.append(
            "inference.name ne doit pas contenir de séparateur de chemin ni '..'."
        )
    return errors


def inference_config_from_params(
    params: PipelineParams,
    *,
    overrides: Mapping[str, Any] | None = None,
    cwd: str | Path | None = None,
) -> InferenceConfig:
    """Construit la configuration depuis ``params.inference``."""
    base = Path(cwd).expanduser().resolve() if cwd else Path.cwd().resolve()
    raw_overrides = {
        key: value
        for key, value in dict(overrides or {}).items()
        if value is not None
    }

    def pick(key: str) -> Any:
        if key in raw_overrides:
            return raw_overrides[key]
        return params.value(f"inference.{key}")

    def pick_path(key: str) -> Path:
        if key in raw_overrides:
            return _resolve_override_path(raw_overrides[key], base)
        resolved = params.path(f"inference.{key}")
        if resolved is None:
            raise InferenceError(f"inference.{key} est obligatoire.")
        return resolved

    config = InferenceConfig(
        model=pick_path("model"),
        source=pick_path("source"),
        imgsz=pick("imgsz"),
        conf=_ratio_value(pick("conf")),
        iou=_ratio_value(pick("iou")),
        device=pick("device"),
        max_det=pick("max_det"),
        save=pick("save"),
        save_txt=pick("save_txt"),
        save_conf=pick("save_conf"),
        project=pick_path("project"),
        name=pick("name"),
        exist_ok=pick("exist_ok"),
    )
    errors = validate_inference_config(config)
    if errors:
        details = "\n".join(f"  - {error}" for error in errors)
        raise InferenceError(
            f"Configuration d'inférence invalide :\n{details}"
        )
    return config


def _next_output_directory(project: Path, name: str) -> Path:
    candidate = project / name
    if not candidate.exists():
        return candidate
    if not candidate.is_dir():
        raise InferenceError(
            f"Chemin de sortie existant mais ce n'est pas un dossier : {candidate}"
        )
    for index in range(2, 10000):
        alternative = project / f"{name}-{index}"
        if not alternative.exists():
            return alternative
        if not alternative.is_dir():
            raise InferenceError(
                "Chemin de sortie existant mais ce n'est pas un dossier : "
                f"{alternative}"
            )
    raise InferenceError(
        f"Impossible de trouver un dossier de sortie disponible pour {candidate}."
    )


def plan_inference(
    params: PipelineParams,
    *,
    overrides: Mapping[str, Any] | None = None,
    cwd: str | Path | None = None,
) -> InferencePlan:
    """Valide les entrées et calcule le plan d'inférence sans lancer YOLO."""
    config = inference_config_from_params(
        params, overrides=overrides, cwd=cwd
    )
    if not config.model.is_file():
        raise InferenceError(f"Modèle entraîné introuvable : {config.model}")
    if not config.source.exists():
        raise InferenceError(f"Source d'inférence introuvable : {config.source}")
    if config.project.exists() and not config.project.is_dir():
        raise InferenceError(
            f"inference.project n'est pas un dossier : {config.project}"
        )

    warnings: list[str] = []
    if config.exist_ok:
        output_dir = config.project / config.name
        if output_dir.exists():
            if not output_dir.is_dir():
                raise InferenceError(
                    "Chemin de sortie existant mais ce n'est pas un dossier : "
                    f"{output_dir}"
                )
            warnings.append(
                "exist_ok=true : le dossier de sortie existant sera réutilisé "
                "(predictions.json pourra être écrasé)."
            )
    else:
        output_dir = _next_output_directory(config.project, config.name)
    report_path = output_dir / "predictions.json"
    return InferencePlan(
        config=config,
        output_dir=output_dir.resolve(),
        report_path=report_path.resolve(),
        model_sha256=_sha256_file(config.model),
        warnings=tuple(warnings),
    )


def build_predict_kwargs(config: InferenceConfig) -> dict[str, Any]:
    """Arguments transmis à ``YOLO(...).predict(...)``."""
    return {
        "source": str(config.source),
        "imgsz": config.imgsz,
        "conf": config.conf,
        "iou": config.iou,
        "device": config.device,
        "max_det": config.max_det,
        "save": config.save,
        "save_txt": config.save_txt,
        "save_conf": config.save_conf,
        "project": str(config.project),
        "name": config.name,
        "exist_ok": config.exist_ok,
    }


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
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
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return _jsonable(tolist())
        except Exception:
            pass
    return str(value)


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


_YOLO_LOCK = threading.Lock()


@lru_cache(maxsize=2)
def _cached_yolo(model_path: str, mtime_ns: int, size: int) -> Any:
    """Charge un modèle YOLO une fois par fichier (clé : chemin + mtime)."""
    from ultralytics import YOLO

    return YOLO(model_path)


def _load_yolo_model(model_path: Path) -> Any:
    resolved = model_path.resolve()
    stat = resolved.stat()
    return _cached_yolo(str(resolved), stat.st_mtime_ns, stat.st_size)


def predict_with_ultralytics(
    model_path: Path, kwargs: dict[str, Any]
) -> Mapping[str, Any]:
    try:
        from ultralytics import YOLO  # noqa: F401
    except Exception as exc:  # pragma: no cover - dépend de l'environnement
        raise InferenceUnavailableError(
            f"Le paquet ultralytics est requis pour l'inférence : {exc}"
        ) from exc
    try:
        with _YOLO_LOCK:
            model = _load_yolo_model(Path(model_path))
            results = list(model.predict(**kwargs))
    except Exception as exc:
        raise InferenceError(
            f"Échec de l'inférence YOLO : {type(exc).__name__}: {exc}"
        ) from exc

    predictions: list[dict[str, Any]] = []
    save_dir: str | None = None
    for result in results:
        names = getattr(result, "names", None)
        if not isinstance(names, Mapping):
            names = {}
        conf_value = getattr(result, "conf", None)
        boxes = getattr(result, "boxes", None)
        detections: list[dict[str, Any]] = []
        if boxes is not None:
            xyxy = getattr(boxes, "xyxy", None)
            confs = getattr(boxes, "conf", None)
            classes = getattr(boxes, "cls", None)
            count = len(xyxy) if xyxy is not None else 0
            for index in range(count):
                class_raw = classes[index] if classes is not None else None
                class_id = int(class_raw) if class_raw is not None else None
                class_name = (
                    str(names.get(class_id, class_id))
                    if class_id is not None
                    else None
                )
                coords = xyxy[index]
                bbox = _jsonable(coords.tolist() if hasattr(coords, "tolist") else coords)
                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": _to_float(confs[index]) if confs is not None else None,
                        "bbox_xyxy": bbox,
                    }
                )
        path_value = getattr(result, "path", None)
        shape = getattr(result, "orig_shape", None)
        result_save_dir = getattr(result, "save_dir", None)
        if result_save_dir:
            save_dir = str(result_save_dir)
        predictions.append(
            {
                "path": str(path_value) if path_value is not None else None,
                "image_size": _jsonable(shape),
                "detections": detections,
                "conf_threshold": _to_float(conf_value),
            }
        )
    return {"predictions": predictions, "save_dir": save_dir}


def predict_single_image(
    model_path: Path,
    image_path: Path,
    *,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.7,
    device: str | int = "cpu",
    max_det: int = 300,
    predictor: Callable[[Path, dict[str, Any]], Any] | None = None,
) -> list[dict[str, Any]]:
    """Infère sur une seule image et retourne la liste de ses détections.

    Fonction réutilisable par l'API Django : aucun fichier de sortie n'est
    écrit (``save=False``), aucun dossier de run n'est créé. Un moteur
    injectable permet les tests sans GPU ni Ultralytics.
    """
    model = Path(model_path)
    source = Path(image_path)
    if not model.is_file():
        raise InferenceError(f"Modèle entraîné introuvable : {model}")
    if not source.is_file():
        raise InferenceError(f"Image d'entrée introuvable : {source}")
    if isinstance(imgsz, bool) or not isinstance(imgsz, int) or imgsz < 32:
        raise InferenceError("imgsz doit être un entier >= 32.")
    if isinstance(max_det, bool) or not isinstance(max_det, int) or max_det < 1:
        raise InferenceError("max_det doit être un entier >= 1.")
    if (
        isinstance(conf, bool)
        or not isinstance(conf, (int, float))
        or not 0.0 <= float(conf) <= 1.0
    ):
        raise InferenceError("conf doit être un nombre dans [0, 1].")
    if (
        isinstance(iou, bool)
        or not isinstance(iou, (int, float))
        or not 0.0 < float(iou) <= 1.0
    ):
        raise InferenceError("iou doit être un nombre dans ]0, 1].")
    kwargs: dict[str, Any] = {
        "source": str(source),
        "imgsz": imgsz,
        "conf": float(conf),
        "iou": float(iou),
        "device": device,
        "max_det": max_det,
        "save": False,
        "save_txt": False,
        "save_conf": False,
    }
    try:
        raw = (
            predictor(model, kwargs)
            if predictor is not None
            else predict_with_ultralytics(model, kwargs)
        )
    except InferenceError:
        raise
    except Exception as exc:
        raise InferenceError(
            f"Échec de l'inférence : {type(exc).__name__}: {exc}"
        ) from exc
    predictions, _ = _normalize_predictions(raw)
    detections: list[dict[str, Any]] = []
    for item in predictions:
        raw_detections = item.get("detections")
        if not isinstance(raw_detections, Sequence) or isinstance(
            raw_detections, (str, bytes)
        ):
            continue
        for detection in raw_detections:
            if isinstance(detection, Mapping):
                detections.append(_jsonable(dict(detection)))
    return detections


def inference_config_dict(config: InferenceConfig) -> dict[str, Any]:
    return {
        "model": config.model.as_posix(),
        "source": config.source.as_posix(),
        "imgsz": config.imgsz,
        "conf": config.conf,
        "iou": config.iou,
        "device": config.device,
        "max_det": config.max_det,
        "save": config.save,
        "save_txt": config.save_txt,
        "save_conf": config.save_conf,
        "project": config.project.as_posix(),
        "name": config.name,
        "exist_ok": config.exist_ok,
    }


def _normalize_predictions(
    raw: Any,
) -> tuple[list[dict[str, Any]], str | None]:
    if isinstance(raw, Mapping):
        raw_predictions = raw.get("predictions", [])
        raw_save_dir = raw.get("save_dir")
        save_dir = str(raw_save_dir) if raw_save_dir else None
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        raw_predictions = list(raw)
        save_dir = None
    else:
        raise InferenceError(
            "Le moteur d'inférence doit retourner une liste de prédictions "
            "ou un mapping {'predictions': [...]}."
        )
    if not isinstance(raw_predictions, Sequence) or isinstance(
        raw_predictions, (str, bytes)
    ):
        raise InferenceError("La liste de prédictions retournée est invalide.")
    predictions: list[dict[str, Any]] = []
    for item in raw_predictions:
        if not isinstance(item, Mapping):
            raise InferenceError(
                "Chaque prédiction doit être un mapping JSON-sérialisable."
            )
        predictions.append(_jsonable(dict(item)))
    return predictions, save_dir


def execute_inference(
    plan: InferencePlan,
    *,
    predictor: Callable[[Path, dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Exécute le plan d'inférence, écrit predictions.json et le retourne."""
    config = plan.config
    if not config.model.is_file():
        raise InferenceError(f"Modèle entraîné introuvable : {config.model}")
    if not config.source.exists():
        raise InferenceError(f"Source d'inférence introuvable : {config.source}")
    try:
        raw_result = (
            predictor(config.model, build_predict_kwargs(config))
            if predictor is not None
            else predict_with_ultralytics(
                config.model, build_predict_kwargs(config)
            )
        )
    except InferenceError:
        raise
    except Exception as exc:
        raise InferenceError(
            f"Échec de l'inférence : {type(exc).__name__}: {exc}"
        ) from exc
    predictions, save_dir = _normalize_predictions(raw_result)
    report = {
        "schema_version": "1.0",
        "type": "inference",
        "created_at": _utc_now(),
        "config": inference_config_dict(config),
        "report_file": plan.report_path.as_posix(),
        "model": {
            "path": config.model.as_posix(),
            "sha256": plan.model_sha256,
        },
        "source": config.source.as_posix(),
        "count": len(predictions),
        "save_dir": save_dir
        if save_dir
        else (plan.output_dir.as_posix() if config.save else None),
        "predictions": predictions,
        "warnings": list(plan.warnings),
    }
    try:
        plan.output_dir.mkdir(parents=True, exist_ok=True)
        plan.report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise InferenceError(
            f"Impossible d'écrire le rapport d'inférence "
            f"{plan.report_path} : {exc}"
        ) from exc
    return report


def format_inference_plan(plan: InferencePlan) -> str:
    config = plan.config
    lines = [
        "=" * 68,
        "INFÉRENCE YOLO - AEROSENSE ML",
        "=" * 68,
        f"Modèle         : {config.model}",
        f"Empreinte      : sha256={plan.model_sha256}",
        f"Source         : {config.source}",
        f"Dossier sortie : {plan.output_dir}",
        f"Rapport cible  : {plan.report_path}",
        f"Image          : {config.imgsz} x {config.imgsz}",
        f"Device         : {config.device}",
        f"Confiance      : {config.conf}",
        f"IoU            : {config.iou}",
        f"max_det        : {config.max_det}",
        f"Sauvegarde     : images={config.save}, txt={config.save_txt}, "
        f"conf={config.save_conf}",
        f"Nom            : {config.name}",
        f"exist_ok       : {config.exist_ok}",
        "Exécution      : planification seule (utiliser --execute pour inférer)",
    ]
    for warning in plan.warnings:
        lines.append(f"AVERTISSEMENT  : {warning}")
    return "\n".join(lines)


def format_inference_report(report: Mapping[str, Any]) -> str:
    lines = [
        "=" * 68,
        "RAPPORT D'INFÉRENCE - AEROSENSE ML",
        "=" * 68,
        f"Fichier        : {report.get('report_file')}",
        f"Source         : {report.get('source')}",
        f"Modèle         : {(report.get('model') or {}).get('path')}",
        f"Images traitées: {report.get('count', 0)}",
    ]
    save_dir = report.get("save_dir")
    if save_dir:
        lines.append(f"Dossier sortie : {save_dir}")
    predictions = report.get("predictions") or []
    if isinstance(predictions, Sequence):
        for item in list(predictions)[:10]:
            if not isinstance(item, Mapping):
                continue
            detections = item.get("detections") or []
            count = len(detections) if isinstance(detections, Sequence) else 0
            lines.append(f"  - {item.get('path')} : {count} détection(s)")
        if len(predictions) > 10:
            lines.append(f"  ... {len(predictions) - 10} autre(s) image(s)")
    return "\n".join(lines)


__all__ = [
    "InferenceConfig",
    "InferenceError",
    "InferencePlan",
    "InferenceUnavailableError",
    "build_predict_kwargs",
    "execute_inference",
    "format_inference_plan",
    "format_inference_report",
    "inference_config_dict",
    "inference_config_from_params",
    "plan_inference",
    "predict_single_image",
    "predict_with_ultralytics",
    "validate_inference_config",
]
