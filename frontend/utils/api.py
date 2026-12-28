"""Client HTTP du frontend vers l'API Django AeroSense."""

from __future__ import annotations

import os
from typing import Any, Mapping, Sequence

import requests


class BackendAPIError(RuntimeError):
    """Erreur normalisée renvoyée par l'API backend ou le réseau."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.details = details

    def __str__(self) -> str:
        return self.message


def backend_base_url() -> str:
    """URL de base interne du backend (variable ``BACKEND_API_URL``)."""
    return os.environ.get("BACKEND_API_URL", "http://localhost:8000").rstrip("/")


def _error_from_response(response: requests.Response) -> BackendAPIError:
    code: str | None = None
    message = (
        f"L'API backend a répondu avec le code HTTP {response.status_code}."
    )
    details: Any = None
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, Mapping):
        error = payload.get("error")
        if isinstance(error, Mapping):
            code = str(error.get("code")) if error.get("code") else None
            message = str(error.get("message") or message)
            details = error.get("details")
        elif payload.get("detail"):
            message = str(payload["detail"])
    return BackendAPIError(
        message,
        status_code=response.status_code,
        code=code,
        details=details,
    )


def _request_json(
    method: str,
    path: str,
    *,
    base_url: str | None = None,
    timeout: float = 15,
    **kwargs: Any,
) -> dict[str, Any]:
    base = (base_url or backend_base_url()).rstrip("/")
    url = f"{base}{path}"
    try:
        response = requests.request(method, url, timeout=timeout, **kwargs)
    except requests.RequestException as exc:
        raise BackendAPIError(
            f"Impossible de joindre l'API backend ({base}) : "
            f"{type(exc).__name__}.",
            code="connection_error",
        ) from exc
    if not response.ok:
        raise _error_from_response(response)
    try:
        payload = response.json()
    except ValueError as exc:
        raise BackendAPIError(
            "Réponse JSON invalide de l'API backend.",
            status_code=response.status_code,
            code="invalid_response",
        ) from exc
    if not isinstance(payload, dict):
        raise BackendAPIError(
            "Réponse inattendue de l'API backend.",
            status_code=response.status_code,
            code="invalid_response",
        )
    return payload


def predict_images(
    files: Sequence[tuple[str, bytes, str]],
    *,
    conf: float | None = None,
    iou: float | None = None,
    imgsz: int | None = None,
    max_det: int | None = None,
    device: str | None = None,
    base_url: str | None = None,
    timeout: float = 180,
) -> dict[str, Any]:
    """Envoie une liste ``(filename, content, content_type)`` à l'API."""
    multipart: list[tuple[str, tuple[str, bytes, str]]] = []
    for filename, content, content_type in files:
        multipart.append(
            (
                "images",
                (
                    str(filename),
                    bytes(content),
                    str(content_type or "application/octet-stream"),
                ),
            )
        )
    if not multipart:
        raise BackendAPIError(
            "Aucune image à envoyer.", code="no_files"
        )
    data: dict[str, Any] = {}
    if conf is not None:
        data["conf"] = f"{float(conf):.4f}"
    if iou is not None:
        data["iou"] = f"{float(iou):.4f}"
    if imgsz is not None:
        data["imgsz"] = int(imgsz)
    if max_det is not None:
        data["max_det"] = int(max_det)
    if device is not None:
        data["device"] = str(device)
    return _request_json(
        "POST",
        "/api/predictions/",
        base_url=base_url,
        timeout=timeout,
        files=multipart,
        data=data or None,
    )


def get_model_info(
    *, base_url: str | None = None, timeout: float = 10
) -> dict[str, Any]:
    """Informations sur le modèle par défaut et les limites d'upload."""
    return _request_json(
        "GET", "/api/models/", base_url=base_url, timeout=timeout
    )


def get_prediction_history(
    *,
    limit: int = 20,
    base_url: str | None = None,
    timeout: float = 10,
) -> list[dict[str, Any]]:
    """Liste les analyses persistées côté backend."""
    payload = _request_json(
        "GET",
        "/api/predictions/history/",
        base_url=base_url,
        timeout=timeout,
        params={"limit": int(limit)},
    )
    items = payload.get("items")
    return list(items) if isinstance(items, list) else []


def get_prediction_history_detail(
    analysis_id: str,
    *,
    base_url: str | None = None,
    timeout: float = 10,
) -> dict[str, Any]:
    """Récupère le rapport complet d'une analyse de l'historique."""
    safe_id = str(analysis_id or "").strip()
    if not safe_id or "/" in safe_id or "\\" in safe_id:
        raise BackendAPIError(
            "Identifiant d'analyse invalide.", code="invalid_analysis_id"
        )
    return _request_json(
        "GET",
        f"/api/predictions/history/{safe_id}/",
        base_url=base_url,
        timeout=timeout,
    )


__all__ = [
    "BackendAPIError",
    "backend_base_url",
    "get_model_info",
    "get_prediction_history",
    "get_prediction_history_detail",
    "predict_images",
]
