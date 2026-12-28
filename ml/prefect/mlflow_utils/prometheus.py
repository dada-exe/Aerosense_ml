"""Export des métriques d'observabilité AeroSense au format Prometheus.

Le module transforme le dictionnaire produit par
``backend.aerosense_api.services.get_observability_metrics`` en texte
d'exposition Prometheus (``text/plain; version=0.0.4``). Il reste sans
dépendance externe et n'expose que des agrégats : aucun nom de fichier
téléversé, chemin local ni secret n'est inclus dans les labels.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
DURATION_STATS = ("mean", "p50", "p95", "max")
TASK_STATUSES = ("ok", "failed", "error", "skipped")


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _number(value: Any) -> float | int | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    if number.is_integer() and abs(number) < 1e15:
        return int(number)
    return number


def _format_number(value: Any) -> str | None:
    number = _number(value)
    if number is None:
        return None
    if isinstance(number, int):
        return str(number)
    return repr(number)


def _escape_label(value: Any) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace('"', '\\"')
    )


def _format_labels(labels: Mapping[str, Any] | None) -> str:
    if not labels:
        return ""
    pairs = [
        f'{key}="{_escape_label(value)}"'
        for key, value in sorted(labels.items())
    ]
    return "{" + ",".join(pairs) + "}"


def _append_family(
    lines: list[str],
    name: str,
    help_text: str,
    samples: Sequence[tuple[Mapping[str, Any] | None, Any]],
) -> None:
    lines.append(f"# HELP {name} {help_text}")
    lines.append(f"# TYPE {name} gauge")
    for labels, value in samples:
        formatted = _format_number(value)
        if formatted is None:
            continue
        lines.append(f"{name}{_format_labels(labels)} {formatted}")


def _timestamp_seconds(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return round(parsed.timestamp(), 3)


def format_prometheus_metrics(payload: Mapping[str, Any]) -> str:
    """Convertit un résumé d'observabilité en métriques Prometheus."""
    root = _mapping(payload)
    tasks = _mapping(root.get("tasks"))
    task_metrics = _mapping(root.get("task_metrics"))
    predictions = _mapping(root.get("predictions"))
    model = _mapping(root.get("model"))
    warnings = root.get("warnings")
    warning_count = len(warnings) if isinstance(warnings, Sequence) and not isinstance(warnings, (str, bytes)) else 0

    lines: list[str] = []

    total_tasks = _number(tasks.get("total")) or 0
    records = _number(task_metrics.get("records"))
    _append_family(
        lines,
        "aerosense_tasks_records",
        "Nombre d'enregistrements de tâches locales lus.",
        [(None, records if records is not None else total_tasks)],
    )

    status_counts = _mapping(tasks.get("status_counts"))
    _append_family(
        lines,
        "aerosense_tasks_status",
        "Nombre total d'exécutions de tâches par statut.",
        [
            ({"status": status}, _number(status_counts.get(status)) or 0)
            for status in TASK_STATUSES
        ],
    )
    _append_family(
        lines,
        "aerosense_tasks_success_rate",
        "Taux de réussite global des tâches (0 à 1).",
        [(None, tasks.get("success_rate"))],
    )
    _append_family(
        lines,
        "aerosense_tasks_failure_rate",
        "Taux d'échec global des tâches (0 à 1).",
        [(None, tasks.get("failure_rate"))],
    )

    task_entries = _mapping(tasks.get("tasks"))
    run_samples: list[tuple[Mapping[str, Any], Any]] = []
    success_samples: list[tuple[Mapping[str, Any], Any]] = []
    failure_samples: list[tuple[Mapping[str, Any], Any]] = []
    duration_samples: list[tuple[Mapping[str, Any], Any]] = []
    cpu_samples: list[tuple[Mapping[str, Any], Any]] = []
    for task_name in sorted(task_entries):
        stats = _mapping(task_entries[task_name])
        for status in TASK_STATUSES:
            run_samples.append(
                (
                    {"task": task_name, "status": status},
                    _number(stats.get(status)) or 0,
                )
            )
        success_samples.append(
            ({"task": task_name}, stats.get("success_rate"))
        )
        failure_samples.append(
            ({"task": task_name}, stats.get("failure_rate"))
        )
        duration = _mapping(stats.get("duration_ms"))
        cpu = _mapping(stats.get("cpu_ms"))
        for stat in DURATION_STATS:
            if stat in duration:
                duration_samples.append(
                    ({"task": task_name, "stat": stat}, duration.get(stat))
                )
            if stat in cpu:
                cpu_samples.append(
                    ({"task": task_name, "stat": stat}, cpu.get(stat))
                )

    _append_family(
        lines,
        "aerosense_task_runs",
        "Nombre d'exécutions par tâche et par statut.",
        run_samples,
    )
    _append_family(
        lines,
        "aerosense_task_success_rate",
        "Taux de réussite par tâche (0 à 1).",
        success_samples,
    )
    _append_family(
        lines,
        "aerosense_task_failure_rate",
        "Taux d'échec par tâche (0 à 1).",
        failure_samples,
    )
    _append_family(
        lines,
        "aerosense_task_duration_milliseconds",
        "Durée des tâches en millisecondes (moyenne, p50, p95, max).",
        duration_samples,
    )
    _append_family(
        lines,
        "aerosense_task_cpu_milliseconds",
        "Temps CPU des tâches en millisecondes (moyenne, p50, p95, max).",
        cpu_samples,
    )

    _append_family(
        lines,
        "aerosense_predictions_analyses",
        "Nombre d'analyses de prédiction conservées dans l'historique.",
        [(None, _number(predictions.get("analyses")) or 0)],
    )
    _append_family(
        lines,
        "aerosense_predictions_images",
        "Nombre cumulé d'images analysées.",
        [(None, _number(predictions.get("images")) or 0)],
    )
    _append_family(
        lines,
        "aerosense_predictions_detections",
        "Nombre cumulé de détections produites.",
        [(None, _number(predictions.get("detections")) or 0)],
    )
    _append_family(
        lines,
        "aerosense_predictions_mean_confidence",
        "Confiance moyenne pondérée des détections (0 à 1).",
        [(None, predictions.get("mean_confidence"))],
    )

    class_counts = _mapping(predictions.get("class_counts"))
    _append_family(
        lines,
        "aerosense_prediction_class_detections",
        "Détections cumulées par classe.",
        [
            ({"class": name}, class_counts.get(name))
            for name in sorted(class_counts)
        ],
    )
    model_versions = _mapping(predictions.get("model_versions"))
    _append_family(
        lines,
        "aerosense_predictions_model_versions",
        "Analyses de prédiction par source et version de modèle.",
        [
            ({"model": key}, model_versions.get(key))
            for key in sorted(model_versions)
        ],
    )

    model_version = model.get("version")
    model_info_samples: list[tuple[Mapping[str, Any], Any]] = [
        (
            {
                "source": model.get("source") or "params",
                "version": "" if model_version in (None, "") else str(model_version),
                "name": model.get("name") or "",
                "file_name": model.get("file_name") or "",
            },
            1,
        )
    ]
    _append_family(
        lines,
        "aerosense_model_active_info",
        "Modèle actif (information, valeur fixe à 1).",
        model_info_samples,
    )
    _append_family(
        lines,
        "aerosense_model_file_size_bytes",
        "Taille du fichier de poids du modèle actif en octets.",
        [(None, model.get("size_bytes"))],
    )

    _append_family(
        lines,
        "aerosense_observability_warnings",
        "Nombre d'avertissements remontés au dernier calcul des métriques.",
        [(None, warning_count)],
    )
    _append_family(
        lines,
        "aerosense_observability_generated_timestamp_seconds",
        "Horodatage Unix de génération des métriques d'observabilité.",
        [(None, _timestamp_seconds(root.get("generated_at")))],
    )

    return "\n".join(lines) + "\n"


__all__ = [
    "CONTENT_TYPE",
    "DURATION_STATS",
    "TASK_STATUSES",
    "format_prometheus_metrics",
]
