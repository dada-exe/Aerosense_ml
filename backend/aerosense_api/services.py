"""Services de prédiction d'images téléversées et d'historique de l'API.

Le module ne dépend pas de Django : il peut être testé seul et réutilisé par
les vues. L'inférence YOLO reste dans ``ml.prefect.vision.inference`` ; le
backend ne fait que valider les fichiers, appeler ce service et persister un
résumé JSON de l'analyse (sans conserver les images téléversées).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml
from PIL import Image, UnidentifiedImageError

DEFAULT_ROOT = Path(__file__).resolve().parents[2]


def _ensure_inference_importable(root: Path) -> None:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


_IMPORT_ROOT = Path(
    os.environ.get("AEROSENSE_ROOT") or DEFAULT_ROOT
).expanduser().resolve()
_ensure_inference_importable(_IMPORT_ROOT)

from ml.prefect.vision.inference import (  # noqa: E402
    InferenceError,
    InferenceUnavailableError,
    predict_single_image,
)
from ml.prefect.vision.model_registry import (  # noqa: E402
    ModelRegistryError,
    active_model,
    resolve_registry_dir,
)
from ml.prefect.mlflow_utils.prometheus import (  # noqa: E402
    CONTENT_TYPE as PROMETHEUS_CONTENT_TYPE,
    format_prometheus_metrics,
)
from ml.prefect.mlflow_utils.task_metrics import (  # noqa: E402
    FILENAME as TASK_METRICS_FILENAME,
    TaskMetricsError,
    read_task_runs,
    record_task_run,
    resolve_metrics_dir,
    summarize_task_runs,
)

LOGGER = logging.getLogger(__name__)
ALLOWED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
ALLOWED_IMAGE_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "BMP"})
ALLOWED_CONTENT_TYPES = frozenset(
    {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "image/bmp",
        "image/x-ms-bmp",
        "application/octet-stream",
    }
)
MAX_IMAGE_PIXELS = 40_000_000
DEFAULT_MAX_FILES = 8
DEFAULT_MAX_FILE_SIZE = 10 * 1024 * 1024
DEFAULT_INFERENCE = {
    "model": "runs/vision/yolo11n_baseline-2/weights/best.pt",
    "imgsz": 640,
    "conf": 0.25,
    "iou": 0.7,
    "max_det": 300,
    "device": "cpu",
}
ANALYSIS_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


class PredictionError(RuntimeError):
    """Erreur métier sérialisable en réponse JSON par les vues."""

    status_code = 400
    default_code = "prediction_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code
        self.status_code = status_code or self.status_code
        self.details = details


class PredictionValidationError(PredictionError):
    status_code = 400
    default_code = "invalid_request"


class PredictionNotFoundError(PredictionError):
    status_code = 404
    default_code = "not_found"


class PredictionServiceError(PredictionError):
    status_code = 500
    default_code = "prediction_failed"


def workspace_root(root: str | Path | None = None) -> Path:
    """Racine du dépôt/workspace contenant ``params.yaml`` et ``runs/``."""
    if root is not None:
        return Path(root).expanduser().resolve()
    configured = os.environ.get("AEROSENSE_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return DEFAULT_ROOT


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _isoformat(moment: datetime) -> str:
    return moment.isoformat().replace("+00:00", "Z")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def _read_params(root: Path) -> dict[str, Any]:
    params_path = root / "params.yaml"
    if not params_path.is_file():
        return {}
    try:
        content = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return dict(content) if isinstance(content, Mapping) else {}


def _load_settings(
    root: Path, *, registry_dir: str | Path | None = None
) -> tuple[
    dict[str, Any],
    Path,
    Path | None,
    dict[str, Any] | None,
    list[str],
]:
    raw = _read_params(root)
    defaults = dict(DEFAULT_INFERENCE)
    inference_section = raw.get("inference")
    if isinstance(inference_section, Mapping):
        for key in defaults:
            if key in inference_section and inference_section[key] is not None:
                defaults[key] = inference_section[key]

    configured_model = Path(str(defaults["model"])).expanduser()
    if not configured_model.is_absolute():
        configured_model = root / configured_model
    model_path = configured_model.resolve()
    deployment: dict[str, Any] | None = None
    warnings: list[str] = []
    try:
        active = active_model(root=root, registry_dir=registry_dir)
    except (ModelRegistryError, OSError) as exc:
        active = None
        warnings.append(
            "Version déployée du registre ignorée, repli sur params.yaml : "
            f"{exc}"
        )
    if active is not None:
        model_path = Path(active["file_path"]).resolve()
        deployment = {
            "source": "registry",
            "version": str(active["version"]),
            "name": str(active.get("name") or model_path.stem),
            "label": str(active.get("name") or ""),
            "notes": str(active.get("notes") or ""),
            "created_at": str(active.get("created_at") or ""),
            "classes": [str(item) for item in (active.get("classes") or [])],
            "registry_dir": str(active.get("registry_dir") or ""),
        }

    data_yaml: Path | None = None
    evaluation = raw.get("evaluation")
    if isinstance(evaluation, Mapping):
        data_value = evaluation.get("data")
        if isinstance(data_value, str) and data_value.strip():
            candidate = Path(data_value).expanduser()
            if not candidate.is_absolute():
                candidate = root / candidate
            if candidate.is_file():
                data_yaml = candidate.resolve()
    return defaults, model_path, data_yaml, deployment, warnings


def _model_classes(
    data_yaml: Path | None, deployment: Mapping[str, Any] | None
) -> list[str]:
    if deployment is not None:
        deployed_classes = deployment.get("classes") or []
        if isinstance(deployed_classes, list) and deployed_classes:
            return [str(item) for item in deployed_classes]
    return _class_names(data_yaml)


def _class_names(data_yaml: Path | None) -> list[str]:
    if data_yaml is None or not data_yaml.is_file():
        return []
    try:
        content = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return []
    if not isinstance(content, Mapping):
        return []
    names = content.get("names")
    if isinstance(names, Mapping):
        def key_order(key: Any) -> tuple[int, str]:
            try:
                return (0, f"{int(key):06d}")
            except (TypeError, ValueError):
                return (1, str(key))

        return [str(names[key]) for key in sorted(names, key=key_order)]
    if isinstance(names, list):
        return [str(item) for item in names]
    return []


def _configured_device() -> str:
    return os.environ.get("PREDICTION_DEVICE", "cpu").strip() or "cpu"


def _configured_history_dir(root: Path) -> Path:
    configured = os.environ.get("PREDICTION_HISTORY_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return root / "storage" / "api_predictions"


def _configured_metrics_dir(root: Path) -> Path:
    return resolve_metrics_dir(root=root)


def _limits(
    max_files: int | None, max_file_size: int | None
) -> tuple[int, int]:
    files = max_files
    if files is None:
        try:
            files = int(
                os.environ.get("PREDICTION_MAX_FILES", DEFAULT_MAX_FILES)
            )
        except ValueError:
            files = DEFAULT_MAX_FILES
    size = max_file_size
    if size is None:
        try:
            size = int(
                os.environ.get(
                    "PREDICTION_MAX_FILE_SIZE", DEFAULT_MAX_FILE_SIZE
                )
            )
        except ValueError:
            size = DEFAULT_MAX_FILE_SIZE
    return max(1, int(files)), max(1, int(size))


def _parse_int_parameter(
    name: str, value: Any, default: int, low: int, high: int
) -> int:
    raw = default if value is None or value == "" else value
    if isinstance(raw, bool):
        raise PredictionValidationError(
            f"Le paramètre {name} doit être un entier.",
            code="invalid_parameter",
        )
    try:
        number = int(raw)
    except (TypeError, ValueError):
        raise PredictionValidationError(
            f"Le paramètre {name} doit être un entier.",
            code="invalid_parameter",
        ) from None
    if number < low or number > high:
        raise PredictionValidationError(
            f"Le paramètre {name} doit être compris entre {low} et {high}.",
            code="invalid_parameter",
        )
    return number


def _parse_float_parameter(
    name: str,
    value: Any,
    default: float,
    low: float,
    high: float,
    *,
    low_inclusive: bool = True,
) -> float:
    raw = default if value is None or value == "" else value
    if isinstance(raw, bool):
        raise PredictionValidationError(
            f"Le paramètre {name} doit être un nombre.",
            code="invalid_parameter",
        )
    try:
        number = float(raw)
    except (TypeError, ValueError):
        raise PredictionValidationError(
            f"Le paramètre {name} doit être un nombre.",
            code="invalid_parameter",
        ) from None
    valid_low = number >= low if low_inclusive else number > low
    if not valid_low or number > high or number != number:
        bracket = f"[{low}, {high}]" if low_inclusive else f"]{low}, {high}]"
        raise PredictionValidationError(
            f"Le paramètre {name} doit être dans {bracket}.",
            code="invalid_parameter",
        )
    return number


def _parse_device(value: Any, default: str) -> str:
    raw = default if value is None or value == "" else value
    if not isinstance(raw, (str, int)) or isinstance(raw, bool):
        raise PredictionValidationError(
            "Le paramètre device doit être un texte non vide.",
            code="invalid_parameter",
        )
    text = str(raw).strip()
    if not text or len(text) > 32:
        raise PredictionValidationError(
            "Le paramètre device doit être un texte non vide (32 caractères max).",
            code="invalid_parameter",
        )
    return text


def _validate_upload(
    upload: Any,
    *,
    index: int,
    max_file_size: int,
) -> tuple[dict[str, Any], bytes]:
    original_name = getattr(upload, "name", None) or f"image_{index + 1}"
    filename = Path(str(original_name).replace("\\", "/")).name
    if not filename:
        raise PredictionValidationError(
            f"Le fichier n°{index + 1} n'a pas de nom valide.",
            code="invalid_filename",
        )
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise PredictionValidationError(
            f"Extension non autorisée pour {filename} "
            f"(attendu : {', '.join(sorted(ALLOWED_EXTENSIONS))}).",
            code="unsupported_file_type",
            details={"filename": filename, "extension": extension},
        )
    content_type = str(getattr(upload, "content_type", "") or "").lower()
    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        raise PredictionValidationError(
            f"Type de contenu non autorisé pour {filename} : {content_type}.",
            code="unsupported_media_type",
            status_code=415,
            details={"filename": filename, "content_type": content_type},
        )
    declared_size = getattr(upload, "size", None)
    if isinstance(declared_size, int) and declared_size > max_file_size:
        raise PredictionValidationError(
            f"Le fichier {filename} dépasse la taille maximale autorisée "
            f"({max_file_size} octets).",
            code="file_too_large",
            status_code=413,
            details={
                "filename": filename,
                "size_bytes": declared_size,
                "max_file_size_bytes": max_file_size,
            },
        )
    try:
        try:
            data = upload.read(max_file_size + 1)
        except TypeError:
            data = upload.read()
    except (OSError, AttributeError) as exc:
        raise PredictionValidationError(
            f"Impossible de lire le fichier {filename} : {exc}",
            code="upload_read_error",
        ) from exc
    if not isinstance(data, (bytes, bytearray)):
        raise PredictionValidationError(
            f"Contenu invalide pour {filename}.",
            code="invalid_upload",
        )
    data = bytes(data)
    if not data:
        raise PredictionValidationError(
            f"Le fichier {filename} est vide.",
            code="empty_file",
            details={"filename": filename},
        )
    if len(data) > max_file_size:
        raise PredictionValidationError(
            f"Le fichier {filename} dépasse la taille maximale autorisée "
            f"({max_file_size} octets).",
            code="file_too_large",
            status_code=413,
            details={
                "filename": filename,
                "size_bytes": len(data),
                "max_file_size_bytes": max_file_size,
            },
        )
    image_format = ""
    width = 0
    height = 0
    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = str(image.format or "").upper()
            width, height = image.size
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            image.load()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        raise PredictionValidationError(
            f"Le fichier {filename} n'est pas une image valide.",
            code="invalid_image",
            details={"filename": filename},
        ) from None
    if image_format not in ALLOWED_IMAGE_FORMATS:
        raise PredictionValidationError(
            f"Format d'image non pris en charge pour {filename} : "
            f"{image_format or 'inconnu'}.",
            code="unsupported_file_type",
            details={"filename": filename, "format": image_format},
        )
    if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
        raise PredictionValidationError(
            f"Résolution non autorisée pour {filename} ({width}x{height}).",
            code="invalid_image_dimensions",
            details={"filename": filename, "width": width, "height": height},
        )
    validated = {
        "filename": filename,
        "content_type": content_type or f"image/{image_format.lower()}",
        "size_bytes": len(data),
        "sha256": _sha256_bytes(data),
        "width": width,
        "height": height,
        "format": image_format,
        "extension": extension,
    }
    return validated, data


def _round_optional(value: Any, digits: int = 6) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return round(number, digits)


def _normalize_detections(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    detections: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        class_id = item.get("class_id")
        try:
            class_id = int(class_id) if class_id is not None else None
        except (TypeError, ValueError):
            class_id = None
        class_name = item.get("class_name")
        if class_name is None and class_id is not None:
            class_name = f"class_{class_id}"
        class_name = str(class_name) if class_name is not None else "inconnu"
        confidence = _round_optional(item.get("confidence"))
        bbox_raw = item.get("bbox_xyxy")
        bbox: list[float] | None = None
        if isinstance(bbox_raw, Sequence) and not isinstance(bbox_raw, (str, bytes)):
            values: list[float] = []
            for coordinate in list(bbox_raw)[:4]:
                rounded = _round_optional(coordinate, 3)
                if rounded is None:
                    values = []
                    break
                values.append(rounded)
            if len(values) == 4:
                bbox = values
        detections.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "bbox_xyxy": bbox,
            }
        )
    return detections


def get_model_info(
    root: str | Path | None = None,
    *,
    max_files: int | None = None,
    max_file_size: int | None = None,
    registry_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Décrit le modèle actif, ses seuils et les limites d'upload.

    La version active du registre local est prioritaire ; si le registre est
    absent ou invalide, le modèle ``inference.model`` de ``params.yaml`` sert
    de repli.
    """
    base = workspace_root(root)
    inference, model_path, data_yaml, deployment, warnings = _load_settings(
        base, registry_dir=registry_dir
    )
    exists = model_path.is_file()
    files_limit, size_limit = _limits(max_files, max_file_size)
    return {
        "model": {
            "name": (
                str(deployment.get("name") or model_path.name)
                if deployment
                else model_path.name
            ),
            "file_name": model_path.name,
            "path": _relative_path(model_path, base),
            "exists": exists,
            "size_bytes": model_path.stat().st_size if exists else None,
            "sha256": _sha256_file(model_path) if exists else None,
            "modified_at": (
                _isoformat(
                    datetime.fromtimestamp(
                        model_path.stat().st_mtime, tz=timezone.utc
                    )
                )
                if exists
                else None
            ),
            "source": "registry" if deployment else "params",
            "version": deployment.get("version") if deployment else None,
        },
        "deployment": deployment,
        "classes": _model_classes(data_yaml, deployment),
        "inference": {
            "imgsz": int(inference["imgsz"]),
            "conf": float(inference["conf"]),
            "iou": float(inference["iou"]),
            "max_det": int(inference["max_det"]),
            "device": _configured_device(),
        },
        "limits": {
            "max_files": files_limit,
            "max_file_size_bytes": size_limit,
            "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
            "max_image_pixels": MAX_IMAGE_PIXELS,
        },
        "warnings": warnings,
    }


def run_upload_prediction(
    uploads: Sequence[Any],
    *,
    conf: Any = None,
    iou: Any = None,
    imgsz: Any = None,
    max_det: Any = None,
    device: Any = None,
    predictor: Any = None,
    root: str | Path | None = None,
    history_dir: str | Path | None = None,
    registry_dir: str | Path | None = None,
    max_files: int | None = None,
    max_file_size: int | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Valide les images, exécute l'inférence et retourne le rapport JSON."""
    base = workspace_root(root)
    files_limit, size_limit = _limits(max_files, max_file_size)
    upload_list = list(uploads)
    if not upload_list:
        raise PredictionValidationError(
            "Aucune image fournie. Ajoutez au moins un fichier image.",
            code="no_files",
        )
    if len(upload_list) > files_limit:
        raise PredictionValidationError(
            f"Trop de fichiers : {len(upload_list)} envoyés pour une limite "
            f"de {files_limit}.",
            code="too_many_files",
            status_code=413,
            details={"count": len(upload_list), "max_files": files_limit},
        )

    inference, model_path, _, deployment, warnings = _load_settings(
        base, registry_dir=registry_dir
    )
    effective = {
        "imgsz": _parse_int_parameter(
            "imgsz", imgsz, int(inference["imgsz"]), 32, 4096
        ),
        "conf": _parse_float_parameter(
            "conf", conf, float(inference["conf"]), 0.0, 1.0
        ),
        "iou": _parse_float_parameter(
            "iou",
            iou,
            float(inference["iou"]),
            0.0,
            1.0,
            low_inclusive=False,
        ),
        "max_det": _parse_int_parameter(
            "max_det", max_det, int(inference["max_det"]), 1, 1000
        ),
        "device": _parse_device(device, _configured_device()),
    }
    if not model_path.is_file():
        raise PredictionServiceError(
            f"Modèle entraîné introuvable : {_relative_path(model_path, base)}.",
            code="model_unavailable",
            status_code=503,
        )

    validated: list[tuple[dict[str, Any], bytes]] = []
    for index, upload in enumerate(upload_list):
        validated.append(
            _validate_upload(
                upload, index=index, max_file_size=size_limit
            )
        )

    model_sha256 = _sha256_file(model_path)
    images: list[dict[str, Any]] = []
    all_confidences: list[float] = []
    class_counts: dict[str, int] = {}
    total_detections = 0

    with tempfile.TemporaryDirectory(prefix="aerosense_uploads_") as temp_dir:
        temp_root = Path(temp_dir)
        for index, (metadata, data) in enumerate(validated):
            temp_file = temp_root / f"upload_{index}{metadata['extension']}"
            temp_file.write_bytes(data)
            started = time.perf_counter()
            try:
                raw_detections = predict_single_image(
                    model_path,
                    temp_file,
                    imgsz=effective["imgsz"],
                    conf=effective["conf"],
                    iou=effective["iou"],
                    device=effective["device"],
                    max_det=effective["max_det"],
                    predictor=predictor,
                )
            except InferenceUnavailableError as exc:
                raise PredictionServiceError(
                    "Le service d'inférence YOLO n'est pas disponible dans "
                    f"ce déploiement : {exc}",
                    code="inference_unavailable",
                    status_code=503,
                ) from exc
            except InferenceError as exc:
                raise PredictionServiceError(
                    f"Échec de l'inférence pour {metadata['filename']} : {exc}",
                    code="inference_failed",
                    status_code=500,
                ) from exc
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            detections = _normalize_detections(raw_detections)
            confidences = [
                float(detection["confidence"])
                for detection in detections
                if detection["confidence"] is not None
            ]
            all_confidences.extend(confidences)
            for detection in detections:
                class_name = str(detection["class_name"])
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
            total_detections += len(detections)
            images.append(
                {
                    **metadata,
                    "processing_ms": elapsed_ms,
                    "detections_count": len(detections),
                    "max_confidence": max(confidences) if confidences else None,
                    "detections": detections,
                }
            )

    created_at = _utc_now()
    record: dict[str, Any] = {
        "schema_version": "1.0",
        "type": "upload_prediction",
        "analysis_id": (
            f"{created_at.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
        ),
        "created_at": _isoformat(created_at),
        "model": {
            "name": (
                str(deployment.get("name") or model_path.name)
                if deployment
                else model_path.name
            ),
            "file_name": model_path.name,
            "path": _relative_path(model_path, base),
            "sha256": model_sha256,
            "size_bytes": model_path.stat().st_size,
            "source": "registry" if deployment else "params",
            "version": deployment.get("version") if deployment else None,
        },
        "config": effective,
        "images_count": len(images),
        "detections_count": total_detections,
        "mean_confidence": (
            round(sum(all_confidences) / len(all_confidences), 6)
            if all_confidences
            else None
        ),
        "max_confidence": max(all_confidences) if all_confidences else None,
        "class_counts": dict(
            sorted(class_counts.items(), key=lambda pair: (-pair[1], pair[0]))
        ),
        "images": images,
        "warnings": list(warnings),
    }

    if persist:
        target_dir = (
            Path(history_dir).expanduser().resolve()
            if history_dir is not None
            else _configured_history_dir(base)
        )
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            (target_dir / f"{record['analysis_id']}.json").write_text(
                json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            record["warnings"].append(
                f"Historique non enregistré : {exc}"
            )
    return record


def _resolve_history_dir(
    root: str | Path | None, history_dir: str | Path | None
) -> Path:
    base = workspace_root(root)
    if history_dir is not None:
        return Path(history_dir).expanduser().resolve()
    return _configured_history_dir(base)


def _load_history_entries(directory: Path) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    try:
        paths = list(directory.glob("*.json"))
    except OSError:
        return []
    entries: list[dict[str, Any]] = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, Mapping):
            continue
        analysis_id = str(data.get("analysis_id") or path.stem)
        images = data.get("images")
        filenames: list[str] = []
        if isinstance(images, list):
            for image in images:
                if isinstance(image, Mapping) and image.get("filename"):
                    filenames.append(str(image["filename"]))
        model = data.get("model") if isinstance(data.get("model"), Mapping) else {}
        entries.append(
            {
                "analysis_id": analysis_id,
                "created_at": str(data.get("created_at", "")),
                "model_name": str(model.get("name") or ""),
                "model_sha256": str(model.get("sha256") or ""),
                "model_version": str(model.get("version") or ""),
                "model_source": str(model.get("source") or ""),
                "images_count": int(data.get("images_count") or 0),
                "detections_count": int(data.get("detections_count") or 0),
                "mean_confidence": data.get("mean_confidence"),
                "class_counts": data.get("class_counts") or {},
                "filenames": filenames,
                "config": data.get("config") or {},
                "warnings": data.get("warnings") or [],
            }
        )
    entries.sort(
        key=lambda item: (item["created_at"], item["analysis_id"]),
        reverse=True,
    )
    return entries


def list_prediction_history(
    *,
    limit: int = 20,
    root: str | Path | None = None,
    history_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Liste les analyses persistées, de la plus récente à la plus ancienne."""
    directory = _resolve_history_dir(root, history_dir)
    entries = _load_history_entries(directory)
    try:
        parsed_limit = max(1, min(100, int(limit)))
    except (TypeError, ValueError):
        parsed_limit = 20
    return entries[:parsed_limit]


def record_prediction_metric(
    status: str,
    *,
    duration_ms: float,
    cpu_ms: float | None = None,
    exit_code: int = 0,
    error: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    root: str | Path | None = None,
    metrics_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Enregistre une tentative de prédiction sans jamais faire échouer l'API."""
    base = workspace_root(root)
    try:
        return record_task_run(
            "prediction.upload",
            status,
            duration_ms=duration_ms,
            cpu_ms=cpu_ms,
            exit_code=exit_code,
            error=error,
            metadata=metadata,
            root=base,
            metrics_dir=metrics_dir,
        )
    except (TaskMetricsError, OSError) as exc:
        LOGGER.warning("Métrique de prédiction non enregistrée : %s", exc)
        return None


def get_observability_metrics(
    *,
    root: str | Path | None = None,
    history_dir: str | Path | None = None,
    registry_dir: str | Path | None = None,
    metrics_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Agrège métriques de tâches, historique de prédictions et modèle actif."""
    base = workspace_root(root)
    warnings: list[str] = []
    try:
        records = read_task_runs(root=base, metrics_dir=metrics_dir)
    except (TaskMetricsError, OSError) as exc:
        records = []
        warnings.append(f"Métriques de tâches illisibles : {exc}")
    summary = summarize_task_runs(records)
    entries = _load_history_entries(_resolve_history_dir(base, history_dir))

    images_total = sum(int(item["images_count"]) for item in entries)
    detections_total = sum(int(item["detections_count"]) for item in entries)
    class_counts: dict[str, int] = {}
    model_versions: dict[str, int] = {}
    weighted_confidence = 0.0
    weighted_count = 0
    for item in entries:
        counts = item.get("class_counts")
        if isinstance(counts, Mapping):
            for label, count in counts.items():
                try:
                    class_counts[str(label)] = class_counts.get(
                        str(label), 0
                    ) + int(count)
                except (TypeError, ValueError):
                    continue
        key = str(item.get("model_source") or "params")
        version = str(item.get("model_version") or "").strip()
        model_key = f"{key}:{version}" if version else key
        model_versions[model_key] = model_versions.get(model_key, 0) + 1
        mean_conf = item.get("mean_confidence")
        detections_count = int(item.get("detections_count") or 0)
        if (
            isinstance(mean_conf, (int, float))
            and not isinstance(mean_conf, bool)
            and detections_count > 0
        ):
            weighted_confidence += float(mean_conf) * detections_count
            weighted_count += detections_count

    model_info = get_model_info(base, registry_dir=registry_dir)
    metrics_path = _configured_metrics_dir(base)
    if metrics_dir is not None and str(metrics_dir).strip():
        metrics_path = Path(metrics_dir).expanduser()
        if not metrics_path.is_absolute():
            metrics_path = base / metrics_path
        metrics_path = metrics_path.resolve()
    warnings.extend(model_info.get("warnings") or [])
    return {
        "generated_at": _isoformat(_utc_now()),
        "model": model_info["model"],
        "deployment": model_info["deployment"],
        "predictions": {
            "analyses": len(entries),
            "images": images_total,
            "detections": detections_total,
            "mean_confidence": (
                round(weighted_confidence / weighted_count, 6)
                if weighted_count
                else None
            ),
            "class_counts": dict(
                sorted(
                    class_counts.items(),
                    key=lambda pair: (-pair[1], pair[0]),
                )
            ),
            "model_versions": dict(sorted(model_versions.items())),
            "latest_at": entries[0]["created_at"] if entries else None,
            "history_path": _relative_path(
                _resolve_history_dir(base, history_dir), base
            ),
        },
        "tasks": summary,
        "task_metrics": {
            "path": _relative_path(
                metrics_path / TASK_METRICS_FILENAME, base
            ),
            "records": len(records),
        },
        "warnings": warnings,
    }


def export_prometheus_metrics(
    *,
    root: str | Path | None = None,
    history_dir: str | Path | None = None,
    registry_dir: str | Path | None = None,
    metrics_dir: str | Path | None = None,
) -> str:
    """Retourne les métriques d'observabilité au format texte Prometheus."""
    payload = get_observability_metrics(
        root=root,
        history_dir=history_dir,
        registry_dir=registry_dir,
        metrics_dir=metrics_dir,
    )
    return format_prometheus_metrics(payload)


def get_prediction_history(
    analysis_id: str,
    *,
    root: str | Path | None = None,
    history_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Retourne le rapport complet d'une analyse persistée."""
    if not ANALYSIS_ID_PATTERN.fullmatch(str(analysis_id or "")):
        raise PredictionValidationError(
            "Identifiant d'analyse invalide.",
            code="invalid_analysis_id",
        )
    directory = _resolve_history_dir(root, history_dir)
    path = directory / f"{analysis_id}.json"
    if not path.is_file():
        raise PredictionNotFoundError(
            f"Analyse introuvable : {analysis_id}",
            code="analysis_not_found",
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PredictionServiceError(
            f"Historique illisible pour {analysis_id} : {exc}",
            code="history_read_error",
        ) from exc
    if not isinstance(data, Mapping):
        raise PredictionServiceError(
            f"Historique invalide pour {analysis_id}.",
            code="history_read_error",
        )
    return dict(data)


__all__ = [
    "ALLOWED_EXTENSIONS",
    "PROMETHEUS_CONTENT_TYPE",
    "PredictionError",
    "PredictionNotFoundError",
    "PredictionServiceError",
    "PredictionValidationError",
    "export_prometheus_metrics",
    "get_model_info",
    "get_observability_metrics",
    "get_prediction_history",
    "list_prediction_history",
    "record_prediction_metric",
    "run_upload_prediction",
    "workspace_root",
]
