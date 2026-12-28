"""Vues JSON de l'API AeroSense (modèles, prédictions, historique)."""

from __future__ import annotations

import logging
import time

from django.conf import settings
from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt

from . import services

LOGGER = logging.getLogger(__name__)


def _error_response(exc: services.PredictionError) -> JsonResponse:
    return JsonResponse(
        {
            "error": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
            }
        },
        status=exc.status_code,
    )


def _method_not_allowed(allowed: str) -> JsonResponse:
    response = JsonResponse(
        {
            "error": {
                "code": "method_not_allowed",
                "message": f"Méthode non autorisée. Utiliser {allowed}.",
                "details": None,
            }
        },
        status=405,
    )
    response["Allow"] = allowed
    return response


def _internal_error() -> JsonResponse:
    return JsonResponse(
        {
            "error": {
                "code": "internal_error",
                "message": "Erreur interne du service de prédiction.",
                "details": None,
            }
        },
        status=500,
    )


def _root() -> str:
    return str(getattr(settings, "AEROSENSE_ROOT", "") or "")


def _history_dir() -> str | None:
    value = getattr(settings, "PREDICTION_HISTORY_DIR", None)
    return str(value) if value else None


def _registry_dir() -> str | None:
    value = getattr(settings, "MODEL_REGISTRY_DIR", None)
    return str(value) if value else None


def _metrics_dir() -> str | None:
    value = getattr(settings, "TASK_METRICS_DIR", None)
    return str(value) if value else None


def _limits() -> tuple[int, int]:
    max_files = int(getattr(settings, "PREDICTION_MAX_FILES", 8))
    max_file_size = int(
        getattr(settings, "PREDICTION_MAX_FILE_SIZE", 10 * 1024 * 1024)
    )
    return max_files, max_file_size


def _device_default() -> str:
    return str(getattr(settings, "PREDICTION_DEVICE", "cpu") or "cpu")


@csrf_exempt
def models_view(request):
    """GET /api/models/ : modèle par défaut, classes et limites d'upload."""
    if request.method != "GET":
        return _method_not_allowed("GET")
    max_files, max_file_size = _limits()
    try:
        payload = services.get_model_info(
            root=_root() or None,
            registry_dir=_registry_dir(),
            max_files=max_files,
            max_file_size=max_file_size,
        )
    except services.PredictionError as exc:
        return _error_response(exc)
    except Exception:  # pragma: no cover - garde-fou serveur
        LOGGER.exception("Erreur lors de la lecture des informations modèle")
        return _internal_error()
    payload["inference"]["device"] = _device_default()
    return JsonResponse(payload)


@csrf_exempt
def predictions_view(request):
    """POST /api/predictions/ : upload multipart et inférence YOLO."""
    if request.method != "POST":
        return _method_not_allowed("POST")
    started = time.perf_counter()
    cpu_started = time.process_time()
    uploads = list(request.FILES.getlist("images"))
    if not uploads:
        uploads = list(request.FILES.getlist("files"))
    max_files, max_file_size = _limits()
    root = _root() or None
    metrics_dir = _metrics_dir()
    try:
        record = services.run_upload_prediction(
            uploads,
            conf=request.POST.get("conf"),
            iou=request.POST.get("iou"),
            imgsz=request.POST.get("imgsz"),
            max_det=request.POST.get("max_det"),
            device=request.POST.get("device") or _device_default(),
            root=root,
            history_dir=_history_dir(),
            registry_dir=_registry_dir(),
            max_files=max_files,
            max_file_size=max_file_size,
        )
    except services.PredictionError as exc:
        LOGGER.info(
            "Upload refusé/échoué code=%s status=%s message=%s",
            exc.code,
            exc.status_code,
            exc.message,
        )
        services.record_prediction_metric(
            "failed",
            duration_ms=(time.perf_counter() - started) * 1000,
            cpu_ms=(time.process_time() - cpu_started) * 1000,
            exit_code=1,
            error=exc.code,
            metadata={
                "error_code": exc.code,
                "status_code": exc.status_code,
                "images_received": len(uploads),
            },
            root=root,
            metrics_dir=metrics_dir,
        )
        return _error_response(exc)
    except Exception:  # pragma: no cover - garde-fou serveur
        LOGGER.exception("Erreur interne pendant la prédiction")
        services.record_prediction_metric(
            "error",
            duration_ms=(time.perf_counter() - started) * 1000,
            cpu_ms=(time.process_time() - cpu_started) * 1000,
            exit_code=1,
            error="internal_error",
            metadata={
                "error_code": "internal_error",
                "status_code": 500,
                "images_received": len(uploads),
            },
            root=root,
            metrics_dir=metrics_dir,
        )
        return _internal_error()
    model = record.get("model") if isinstance(record.get("model"), dict) else {}
    services.record_prediction_metric(
        "ok",
        duration_ms=(time.perf_counter() - started) * 1000,
        cpu_ms=(time.process_time() - cpu_started) * 1000,
        exit_code=0,
        metadata={
            "analysis_id": record.get("analysis_id"),
            "images_count": record.get("images_count", 0),
            "detections_count": record.get("detections_count", 0),
            "model_source": model.get("source"),
            "model_version": model.get("version"),
        },
        root=root,
        metrics_dir=metrics_dir,
    )
    LOGGER.info(
        "Prédiction terminée analysis_id=%s images=%s detections=%s",
        record.get("analysis_id"),
        record.get("images_count"),
        record.get("detections_count"),
    )
    return JsonResponse(record, status=201)


@csrf_exempt
def history_list_view(request):
    """GET /api/predictions/history/ : résumés des analyses persistées."""
    if request.method != "GET":
        return _method_not_allowed("GET")
    limit = request.GET.get("limit", "20")
    try:
        items = services.list_prediction_history(
            limit=int(limit),
            root=_root() or None,
            history_dir=_history_dir(),
        )
    except (TypeError, ValueError):
        return JsonResponse(
            {
                "error": {
                    "code": "invalid_parameter",
                    "message": "Le paramètre limit doit être un entier.",
                    "details": None,
                }
            },
            status=400,
        )
    except services.PredictionError as exc:
        return _error_response(exc)
    except Exception:  # pragma: no cover - garde-fou serveur
        LOGGER.exception("Erreur lors de la lecture de l'historique")
        return _internal_error()
    return JsonResponse({"count": len(items), "items": items})


@csrf_exempt
def metrics_view(request):
    """GET /api/metrics/ : métriques agrégées des tâches et prédictions."""
    if request.method != "GET":
        return _method_not_allowed("GET")
    try:
        payload = services.get_observability_metrics(
            root=_root() or None,
            history_dir=_history_dir(),
            registry_dir=_registry_dir(),
            metrics_dir=_metrics_dir(),
        )
    except services.PredictionError as exc:
        return _error_response(exc)
    except Exception:  # pragma: no cover - garde-fou serveur
        LOGGER.exception("Erreur lors de la lecture des métriques")
        return _internal_error()
    return JsonResponse(payload)


@csrf_exempt
def prometheus_metrics_view(request):
    """GET /api/metrics/prometheus/ : export texte pour Prometheus/Grafana."""
    if request.method != "GET":
        return _method_not_allowed("GET")
    try:
        body = services.export_prometheus_metrics(
            root=_root() or None,
            history_dir=_history_dir(),
            registry_dir=_registry_dir(),
            metrics_dir=_metrics_dir(),
        )
    except services.PredictionError as exc:
        return _error_response(exc)
    except Exception:  # pragma: no cover - garde-fou serveur
        LOGGER.exception("Erreur lors de l'export des métriques Prometheus")
        return _internal_error()
    return HttpResponse(body, content_type=services.PROMETHEUS_CONTENT_TYPE)


@csrf_exempt
def history_detail_view(request, analysis_id: str):
    """GET /api/predictions/history/<analysis_id>/ : rapport complet."""
    if request.method != "GET":
        return _method_not_allowed("GET")
    try:
        record = services.get_prediction_history(
            analysis_id,
            root=_root() or None,
            history_dir=_history_dir(),
        )
    except services.PredictionError as exc:
        return _error_response(exc)
    except Exception:  # pragma: no cover - garde-fou serveur
        LOGGER.exception("Erreur lors de la lecture d'une analyse")
        return _internal_error()
    return JsonResponse(record)
