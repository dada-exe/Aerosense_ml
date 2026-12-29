"""Métriques locales d'exécution des tâches AeroSense ML.

Chaque tâche terminée (commande CLI, tentative de prédiction backend) peut
ajouter une ligne JSON dans ``storage/observability/task_runs.jsonl`` (ou
``TASK_METRICS_DIR``). Le fichier est append-only, sans identifiants de
fichiers téléversés ni contenu d'image.

Le module reste volontairement sans dépendance externe : il calcule les
durées, le temps CPU, les taux de réussite/échec et des percentiles par tâche.
Il ne remplace ni les logs Docker ni un futur exporteur Prometheus/Grafana.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = "1.0"
FILENAME = "task_runs.jsonl"
STATUSES = ("ok", "failed", "error", "skipped")
FAILURE_STATUSES = frozenset({"failed", "error"})
MAX_ERROR_LENGTH = 500
MAX_TASK_LENGTH = 120


class TaskMetricsError(ValueError):
    """Erreur de validation, de lecture ou d'écriture des métriques."""


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _resolve_root(root: str | Path | None) -> Path:
    if root is not None:
        return Path(root).expanduser().resolve()
    configured = os.environ.get("AEROSENSE_ROOT", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return Path.cwd().resolve()


def resolve_metrics_dir(
    root: str | Path | None = None,
    metrics_dir: str | Path | None = None,
) -> Path:
    """Résout le dossier des métriques : argument > env > storage/observability."""
    base = _resolve_root(root)
    configured: str | Path | None = metrics_dir
    if configured is None or not str(configured).strip():
        configured = os.environ.get("TASK_METRICS_DIR", "").strip() or None
    if configured is None:
        return (base / "storage" / "observability").resolve()
    path = Path(configured).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _validate_task(task: Any) -> str:
    if not isinstance(task, str) or not task.strip():
        raise TaskMetricsError("Le nom de tâche doit être un texte non vide.")
    cleaned = task.strip()
    if len(cleaned) > MAX_TASK_LENGTH:
        raise TaskMetricsError(
            f"Le nom de tâche dépasse {MAX_TASK_LENGTH} caractères."
        )
    if any(ord(char) < 32 for char in cleaned):
        raise TaskMetricsError(
            "Le nom de tâche ne doit pas contenir de caractère de contrôle."
        )
    return cleaned


def _validate_status(status: Any) -> str:
    if status not in STATUSES:
        raise TaskMetricsError(
            f"Statut de tâche invalide : {status!r} "
            f"(attendu : {', '.join(STATUSES)})."
        )
    return str(status)


def _validate_duration(value: Any, name: str, *, required: bool) -> float | None:
    if value is None:
        if required:
            raise TaskMetricsError(f"{name} est requis.")
        return None
    if isinstance(value, bool):
        raise TaskMetricsError(f"{name} doit être un nombre >= 0.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise TaskMetricsError(f"{name} doit être un nombre >= 0.") from None
    if not math.isfinite(number) or number < 0:
        raise TaskMetricsError(f"{name} doit être un nombre fini >= 0.")
    return round(number, 1)


def _validate_exit_code(value: Any) -> int:
    if isinstance(value, bool):
        raise TaskMetricsError("exit_code doit être un entier.")
    try:
        code = int(value)
    except (TypeError, ValueError):
        raise TaskMetricsError("exit_code doit être un entier.") from None
    return code


def _validate_error(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[:MAX_ERROR_LENGTH]


def _validate_metadata(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TaskMetricsError("metadata doit être un objet JSON.")
    metadata = dict(value)
    try:
        encoded = json.dumps(
            metadata, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
    except (TypeError, ValueError) as exc:
        raise TaskMetricsError(
            f"metadata n'est pas sérialisable en JSON : {exc}"
        ) from exc
    decoded = json.loads(encoded)
    if not isinstance(decoded, dict):  # pragma: no cover - défensif
        raise TaskMetricsError("metadata doit être un objet JSON.")
    return decoded


def record_task_run(
    task: str,
    status: str,
    *,
    duration_ms: float,
    cpu_ms: float | None = None,
    exit_code: int = 0,
    error: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    root: str | Path | None = None,
    metrics_dir: str | Path | None = None,
    recorded_at: str | None = None,
) -> dict[str, Any]:
    """Ajoute un enregistrement de tâche dans le fichier JSONL."""
    record = {
        "schema_version": SCHEMA_VERSION,
        "recorded_at": recorded_at or _utc_now(),
        "task": _validate_task(task),
        "status": _validate_status(status),
        "exit_code": _validate_exit_code(exit_code),
        "duration_ms": _validate_duration(duration_ms, "duration_ms", required=True),
        "cpu_ms": _validate_duration(cpu_ms, "cpu_ms", required=False),
        "error": _validate_error(error),
        "metadata": _validate_metadata(metadata),
    }
    line = json.dumps(
        record, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    directory = resolve_metrics_dir(root, metrics_dir)
    target = directory / FILENAME
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError as exc:
        raise TaskMetricsError(
            f"Impossible d'enregistrer les métriques dans {target} : {exc}"
        ) from exc
    return record


def _parse_record(data: Any) -> dict[str, Any] | None:
    if not isinstance(data, Mapping):
        return None
    if data.get("schema_version") != SCHEMA_VERSION:
        return None
    task = data.get("task")
    status = data.get("status")
    recorded_at = data.get("recorded_at")
    if not isinstance(task, str) or not task.strip():
        return None
    if status not in STATUSES:
        return None
    if not isinstance(recorded_at, str) or not recorded_at.strip():
        return None
    try:
        exit_code = int(data.get("exit_code", 0))
        duration_ms = float(data.get("duration_ms"))
        raw_cpu = data.get("cpu_ms")
        cpu_ms = None if raw_cpu is None else float(raw_cpu)
    except (TypeError, ValueError):
        return None
    if isinstance(data.get("exit_code"), bool):
        return None
    if not math.isfinite(duration_ms) or duration_ms < 0:
        return None
    if cpu_ms is not None and (not math.isfinite(cpu_ms) or cpu_ms < 0):
        return None
    metadata = data.get("metadata")
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        return None
    error = data.get("error")
    if error is not None and not isinstance(error, str):
        return None
    return {
        "schema_version": SCHEMA_VERSION,
        "recorded_at": recorded_at.strip(),
        "task": task.strip(),
        "status": str(status),
        "exit_code": exit_code,
        "duration_ms": round(duration_ms, 1),
        "cpu_ms": None if cpu_ms is None else round(cpu_ms, 1),
        "error": error,
        "metadata": dict(metadata),
    }


def read_task_runs(
    *,
    root: str | Path | None = None,
    metrics_dir: str | Path | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Lit les enregistrements valides, du plus ancien au plus récent.

    Les lignes vides ou corrompues sont ignorées pour ne pas bloquer
    l'observabilité sur un fichier append-only partiellement écrit.
    """
    parsed_limit: int | None = None
    if limit is not None:
        if isinstance(limit, bool):
            raise TaskMetricsError("limit doit être un entier >= 1.")
        try:
            parsed_limit = int(limit)
        except (TypeError, ValueError):
            raise TaskMetricsError("limit doit être un entier >= 1.") from None
        if parsed_limit < 1:
            raise TaskMetricsError("limit doit être un entier >= 1.")
    directory = resolve_metrics_dir(root, metrics_dir)
    target = directory / FILENAME
    if not target.exists():
        return []
    if not target.is_file():
        raise TaskMetricsError(
            f"Le chemin des métriques n'est pas un fichier : {target}"
        )
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise TaskMetricsError(
            f"Impossible de lire les métriques {target} : {exc}"
        ) from exc
    records: list[dict[str, Any]] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        parsed = _parse_record(payload)
        if parsed is not None:
            records.append(parsed)
    if parsed_limit is not None:
        return records[-parsed_limit:]
    return records


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    index = max(
        0, min(len(sorted_values) - 1, math.ceil(fraction * len(sorted_values)) - 1)
    )
    return float(sorted_values[index])


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _duration_stats(values: Iterable[float | None]) -> dict[str, float | None]:
    numbers = sorted(float(value) for value in values if value is not None)
    if not numbers:
        return {
            "mean": None,
            "p50": None,
            "p95": None,
            "max": None,
        }
    return {
        "mean": round(_mean(numbers), 1),
        "p50": round(_percentile(numbers, 0.5), 1),
        "p95": round(_percentile(numbers, 0.95), 1),
        "max": round(max(numbers), 1),
    }


def summarize_task_runs(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Agrège les enregistrements par statut, durée et tâche."""
    valid = [record for record in records if isinstance(record, Mapping)]
    total = len(valid)
    status_counts = {status: 0 for status in STATUSES}
    errors: dict[str, int] = {}
    tasks: dict[str, list[Mapping[str, Any]]] = {}
    for record in valid:
        status = str(record.get("status"))
        if status in status_counts:
            status_counts[status] += 1
        task = str(record.get("task") or "")
        if task:
            tasks.setdefault(task, []).append(record)
        error = record.get("error")
        if isinstance(error, str) and error.strip():
            key = error.strip()[:MAX_ERROR_LENGTH]
            errors[key] = errors.get(key, 0) + 1

    ok_count = status_counts["ok"]
    failure_count = sum(status_counts[status] for status in FAILURE_STATUSES)
    duration_stats = _duration_stats(
        record.get("duration_ms") for record in valid
    )
    cpu_stats = _duration_stats(record.get("cpu_ms") for record in valid)

    by_task: dict[str, dict[str, Any]] = {}
    for task in sorted(tasks):
        entries = sorted(
            tasks[task],
            key=lambda item: str(item.get("recorded_at") or ""),
        )
        task_status = {status: 0 for status in STATUSES}
        for entry in entries:
            status = str(entry.get("status"))
            if status in task_status:
                task_status[status] += 1
        task_total = len(entries)
        task_ok = task_status["ok"]
        task_failures = sum(task_status[status] for status in FAILURE_STATUSES)
        task_durations = _duration_stats(
            entry.get("duration_ms") for entry in entries
        )
        task_cpu = _duration_stats(entry.get("cpu_ms") for entry in entries)
        last = entries[-1]
        by_task[task] = {
            "runs": task_total,
            "ok": task_ok,
            "failed": task_status["failed"],
            "error": task_status["error"],
            "skipped": task_status["skipped"],
            "success_rate": (
                round(task_ok / task_total, 4) if task_total else None
            ),
            "failure_rate": (
                round(task_failures / task_total, 4) if task_total else None
            ),
            "duration_ms": task_durations,
            "cpu_ms": task_cpu,
            "total_duration_ms": round(
                sum(float(entry.get("duration_ms") or 0) for entry in entries),
                1,
            ),
            "last_run_at": str(last.get("recorded_at") or ""),
            "last_status": str(last.get("status") or ""),
        }

    return {
        "total": total,
        "status_counts": status_counts,
        "success_rate": round(ok_count / total, 4) if total else None,
        "failure_rate": (
            round(failure_count / total, 4) if total else None
        ),
        "duration_ms": duration_stats,
        "cpu_ms": cpu_stats,
        "tasks": by_task,
        "errors": dict(
            sorted(errors.items(), key=lambda pair: (-pair[1], pair[0]))
        ),
    }


def format_task_metrics(
    summary: Mapping[str, Any],
    *,
    source: str | None = None,
    recent: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Rendu texte lisible pour la commande ``metrics show``."""
    lines = [
        "=" * 86,
        "MÉTRIQUES DES TÂCHES - AEROSENSE ML",
        "=" * 86,
    ]
    if source:
        lines.append(f"Source         : {source}")
    total = int(summary.get("total") or 0)
    status_counts = summary.get("status_counts") or {}
    success_rate = summary.get("success_rate")
    failure_rate = summary.get("failure_rate")
    lines.append(f"Enregistrements: {total}")
    lines.append(
        "Statuts        : "
        f"ok={status_counts.get('ok', 0)} "
        f"failed={status_counts.get('failed', 0)} "
        f"error={status_counts.get('error', 0)} "
        f"skipped={status_counts.get('skipped', 0)}"
    )
    if total:
        lines.append(
            "Taux réussite  : "
            f"{float(success_rate or 0) * 100:.2f} % "
            f"| Taux échec : {float(failure_rate or 0) * 100:.2f} %"
        )
    durations = summary.get("duration_ms") or {}
    cpu = summary.get("cpu_ms") or {}
    if durations.get("mean") is not None:
        lines.append(
            "Durée (ms)     : "
            f"moyenne={durations.get('mean')} "
            f"p50={durations.get('p50')} "
            f"p95={durations.get('p95')} "
            f"max={durations.get('max')}"
        )
    if cpu.get("mean") is not None:
        lines.append(
            "CPU (ms)       : "
            f"moyenne={cpu.get('mean')} p95={cpu.get('p95')} "
            f"max={cpu.get('max')}"
        )
    tasks = summary.get("tasks") or {}
    if not tasks:
        lines.append("")
        lines.append("Aucune tâche enregistrée.")
    else:
        lines.append("")
        header = (
            f"{'TÂCHE':<34} {'RUNS':>4} {'OK':>4} {'ÉCHEC':>5} "
            f"{'ERREUR':>6} {'RÉUSSITE':>8} {'MOY ms':>8} {'P95 ms':>8}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for task, stats in tasks.items():
            name = task if len(task) <= 32 else task[:29] + "..."
            rate = stats.get("success_rate")
            rate_text = f"{float(rate) * 100:.1f}%" if rate is not None else "-"
            mean_ms = (stats.get("duration_ms") or {}).get("mean")
            p95_ms = (stats.get("duration_ms") or {}).get("p95")
            lines.append(
                f"{name:<34} {int(stats.get('runs') or 0):>4} "
                f"{int(stats.get('ok') or 0):>4} "
                f"{int(stats.get('failed') or 0):>5} "
                f"{int(stats.get('error') or 0):>6} "
                f"{rate_text:>8} "
                f"{('-' if mean_ms is None else mean_ms)!s:>8} "
                f"{('-' if p95_ms is None else p95_ms)!s:>8}"
            )
    errors = summary.get("errors") or {}
    if errors:
        lines.append("")
        lines.append("Erreurs fréquentes :")
        for message, count in list(errors.items())[:5]:
            lines.append(f"  {count}x {message}")
    if recent:
        lines.append("")
        lines.append("Derniers enregistrements :")
        for record in recent:
            error = record.get("error")
            suffix = f" error={error}" if error else ""
            lines.append(
                f"  {record.get('recorded_at')}  {record.get('task')}  "
                f"{record.get('status')}  {record.get('duration_ms')} ms"
                f"{suffix}"
            )
    return "\n".join(lines)


__all__ = [
    "FAILURE_STATUSES",
    "FILENAME",
    "SCHEMA_VERSION",
    "STATUSES",
    "TaskMetricsError",
    "format_task_metrics",
    "read_task_runs",
    "record_task_run",
    "resolve_metrics_dir",
    "summarize_task_runs",
]
