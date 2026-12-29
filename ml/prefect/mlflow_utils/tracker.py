"""Suivi des expériences YOLO : JSON local reproductible + MLflow optionnel.

Le suivi local fonctionne toujours, même sans MLflow installé ni serveur
Prefect/MLflow. Chaque appel à :func:`log_experiment` :

- lit le dossier d'exécution Ultralytics (``args.yaml``, ``results.csv``,
  poids et artefacts) ;
- calcule les empreintes des fichiers clés, du fichier ``params.yaml``, du
  dataset (``data.yaml``), du manifeste de split et de la provenance ;
- collecte le commit Git courant et l'état propre/sale du dépôt ;
- écrit un enregistrement JSON dans ``runs/vision/experiments/`` ;
- si une URI MLflow est configurée (paramètre, CLI ou variable
  d'environnement ``MLFLOW_TRACKING_URI``) et que le paquet ``mlflow`` est
  installé, envoie paramètres, métriques, tags et artefacts à MLflow.

Le dossier d'exécution n'est jamais modifié.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import importlib.metadata
import json
import logging
import math
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

from ml.prefect.vision.params import PipelineParams, load_params

ROOT = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = "1.0"
DEFAULT_PARAMS_FILE = ROOT / "params.yaml"
DEFAULT_EXPERIMENT_NAME = "aerosense-vision"
MLFLOW_OK_STATUSES = frozenset({"logged", "disabled"})

YOLO_ARTIFACTS: tuple[tuple[str, str], ...] = (
    ("args.yaml", "config"),
    ("results.csv", "metrics_csv"),
    ("results.png", "plot"),
    ("weights/best.pt", "weights_best"),
    ("weights/last.pt", "weights_last"),
)
METRIC_FIELDS = ("precision", "recall", "map50", "map50_95")
SAFE_NAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")

LOGGER = logging.getLogger(__name__)


class ExperimentError(ValueError):
    """Erreur de lecture, d'écriture ou de validation d'une expérience."""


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


def _portable_path(path: Path, root: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _as_epoch(value: float) -> int | float:
    return int(value) if value.is_integer() else value


def _find_column(columns: list[str], predicate) -> str | None:
    for column in columns:
        if predicate(column.strip().lower()):
            return column
    return None


def _resolve_metric_columns(columns: list[str]) -> dict[str, str | None]:
    return {
        "precision": _find_column(columns, lambda name: "precision" in name),
        "recall": _find_column(columns, lambda name: "recall" in name),
        "map50_95": _find_column(columns, lambda name: "map50-95" in name),
        "map50": _find_column(
            columns,
            lambda name: "map50" in name and "map50-95" not in name,
        ),
    }


def read_yolo_run(run_dir: str | Path) -> dict[str, Any]:
    """Lit les paramètres, métriques et artefacts clés d'un run Ultralytics."""
    run = Path(run_dir).expanduser().resolve()
    if not run.is_dir():
        raise ExperimentError(f"Dossier de run introuvable : {run}")

    args_path = run / "args.yaml"
    if not args_path.is_file():
        raise ExperimentError(f"Fichier args.yaml introuvable : {args_path}")
    try:
        args = yaml.safe_load(args_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ExperimentError(
            f"Lecture impossible de {args_path} : {exc}"
        ) from exc
    if not isinstance(args, Mapping):
        raise ExperimentError(
            f"{args_path} doit contenir un objet YAML (mapping)."
        )

    results_path = run / "results.csv"
    if not results_path.is_file():
        raise ExperimentError(
            f"Fichier results.csv introuvable : {results_path}"
        )
    try:
        with results_path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ExperimentError(
                    f"{results_path} ne contient pas d'en-tête CSV."
                )
            columns = [str(name) for name in reader.fieldnames]
            metric_columns = _resolve_metric_columns(columns)
            if not any(metric_columns.values()):
                raise ExperimentError(
                    f"Aucune métrique YOLO reconnue dans {results_path}."
                )
            if _find_column(columns, lambda name: name == "epoch") is None:
                raise ExperimentError(
                    f"Colonne 'epoch' absente de {results_path}."
                )

            rows: list[dict[str, Any]] = []
            duration: float | None = None
            for index, raw_row in enumerate(reader, start=2):
                epoch = _as_float(raw_row.get("epoch"))
                if epoch is None:
                    raise ExperimentError(
                        f"Époque invalide dans {results_path} ligne {index}."
                    )
                row: dict[str, Any] = {"epoch": _as_epoch(epoch)}
                for field in METRIC_FIELDS:
                    column = metric_columns[field]
                    row[field] = (
                        _as_float(raw_row.get(column)) if column else None
                    )
                rows.append(row)
                last_time = _as_float(raw_row.get("time"))
                if last_time is not None:
                    duration = last_time
    except OSError as exc:
        raise ExperimentError(
            f"Lecture impossible de {results_path} : {exc}"
        ) from exc

    if not rows:
        raise ExperimentError(f"Aucune époque trouvée dans {results_path}.")

    def _rank(row: Mapping[str, Any]) -> tuple[float, float, float, float]:
        def score(value: Any) -> float:
            return (
                float(value)
                if isinstance(value, (int, float))
                else float("-inf")
            )

        return (
            score(row.get("map50_95")),
            score(row.get("map50")),
            score(row.get("precision")),
            -float(row["epoch"]),
        )

    best = max(rows, key=_rank)
    final = rows[-1]
    return {
        "name": run.name,
        "path": run,
        "args": dict(args),
        "epochs_completed": len(rows),
        "duration_seconds": duration,
        "best": dict(best),
        "final": dict(final),
    }


def collect_artifacts(run_dir: str | Path) -> list[dict[str, Any]]:
    """Liste et empreinte les artefacts connus présents dans le run."""
    run = Path(run_dir).expanduser().resolve()
    artifacts: list[dict[str, Any]] = []
    for relative, kind in YOLO_ARTIFACTS:
        path = run / relative
        if not path.is_file():
            continue
        artifacts.append(
            {
                "path": relative,
                "kind": kind,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    return artifacts


def _run_git(repo_root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        check=False,
    )


def collect_git_state(repo_root: str | Path = ROOT) -> dict[str, Any]:
    """Retourne le commit, la branche et l'état sale éventuel du dépôt."""
    root = Path(repo_root).expanduser().resolve()
    unavailable = {
        "available": False,
        "commit": None,
        "branch": None,
        "dirty": None,
        "changed_files": None,
    }
    try:
        commit_result = _run_git(root, "rev-parse", "HEAD")
    except (OSError, subprocess.SubprocessError):
        return unavailable
    if commit_result.returncode != 0:
        return unavailable
    commit = commit_result.stdout.strip() or None

    branch = None
    try:
        branch_result = _run_git(root, "branch", "--show-current")
        if branch_result.returncode == 0:
            branch = branch_result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        branch = None

    dirty = None
    changed_files = None
    try:
        status_result = _run_git(root, "status", "--porcelain")
        if status_result.returncode == 0:
            status_lines = [
                line for line in status_result.stdout.splitlines() if line.strip()
            ]
            dirty = bool(status_lines)
            changed_files = len(status_lines)
    except (OSError, subprocess.SubprocessError):
        dirty = None
        changed_files = None

    return {
        "available": True,
        "commit": commit,
        "branch": branch,
        "dirty": dirty,
        "changed_files": changed_files,
    }


def _resolve_dataset_state(
    args: Mapping[str, Any],
    params: PipelineParams,
    repo_root: Path,
) -> dict[str, Any]:
    data_yaml: Path | None = None
    dataset_dir: Path | None = None
    candidates: list[Path] = []
    raw_data = args.get("data")
    if isinstance(raw_data, str) and raw_data.strip():
        candidate = Path(raw_data.strip()).expanduser()
        if not candidate.is_absolute():
            candidate = repo_root / candidate
        candidates.append(candidate)
    params_dataset = params.path("paths.dataset")
    if params_dataset is not None:
        candidates.append(Path(params_dataset))

    def _split_candidate(path: Path) -> tuple[Path, Path]:
        if path.suffix.lower() in {".yaml", ".yml"}:
            return path.parent, path
        return path, path / "data.yaml"

    for candidate in candidates:
        candidate_dir, candidate_yaml = _split_candidate(candidate)
        if candidate_yaml.is_file():
            dataset_dir, data_yaml = candidate_dir, candidate_yaml
            break
        # Un chemin ``data.yaml`` absent n'est retenu que si son dossier
        # parent est un vrai dossier dataset (différent de la racine du
        # dépôt), pour éviter qu'un chemin Windows ``C:\\...`` relu sous
        # Linux retombe sur la racine du dépôt.
        if (
            candidate.suffix.lower() in {".yaml", ".yml"}
            and candidate_dir.is_dir()
            and candidate_dir != repo_root
        ):
            dataset_dir, data_yaml = candidate_dir, candidate_yaml
            break
        if (
            candidate.suffix.lower() not in {".yaml", ".yml"}
            and candidate.is_dir()
        ):
            dataset_dir, data_yaml = candidate, candidate_yaml
            break
    if data_yaml is None and candidates:
        # Conserve le chemin déclaré même s'il est introuvable (ex. run
        # entraîné sous Windows puis journalisé depuis un conteneur Linux).
        dataset_dir, data_yaml = _split_candidate(candidates[0])

    state: dict[str, Any] = {
        "dataset": (
            _portable_path(dataset_dir, repo_root) if dataset_dir else None
        ),
        "data_yaml": (
            _portable_path(data_yaml, repo_root) if data_yaml else None
        ),
        "data_yaml_sha256": None,
        "provenance": None,
        "provenance_sha256": None,
        "manifest": None,
        "manifest_sha256": None,
    }
    if data_yaml is not None and data_yaml.is_file():
        state["data_yaml_sha256"] = _sha256_file(data_yaml)

    if dataset_dir is not None:
        provenance = dataset_dir / "dataset_provenance.json"
        if provenance.is_file():
            state["provenance"] = _portable_path(provenance, repo_root)
            state["provenance_sha256"] = _sha256_file(provenance)

    manifest = params.path("paths.manifest")
    if manifest is not None:
        state["manifest"] = _portable_path(manifest, repo_root)
        if manifest.is_file():
            state["manifest_sha256"] = _sha256_file(manifest)
    return state


def _read_record(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExperimentError(
            f"Enregistrement d'expérience illisible : {path} ({exc})"
        ) from exc
    if not isinstance(payload, dict):
        raise ExperimentError(
            f"Enregistrement d'expérience invalide (objet attendu) : {path}"
        )
    return payload


def _write_record(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(record, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _safe_name(name: str) -> str:
    cleaned = SAFE_NAME_PATTERN.sub("_", name).strip("._")
    return cleaned or "run"


def _record_path_for(
    tracking_dir: Path,
    run_name: str,
    portable_run_path: str,
) -> tuple[Path, dict[str, Any] | None]:
    candidate = tracking_dir / f"{_safe_name(run_name)}.json"
    if not candidate.is_file():
        return candidate, None
    previous = _read_record(candidate)
    previous_path = (previous.get("run") or {}).get("path")
    if previous_path == portable_run_path:
        return candidate, previous
    suffix = hashlib.sha1(portable_run_path.encode("utf-8")).hexdigest()[:8]
    return tracking_dir / f"{_safe_name(run_name)}-{suffix}.json", None


def _import_mlflow() -> tuple[Any | None, str | None]:
    try:
        importlib.metadata.version("mlflow")
    except importlib.metadata.PackageNotFoundError:
        return None, "Paquet Python mlflow non installé."
    except Exception as exc:  # pragma: no cover - environnement exotique
        return None, f"Métadonnées mlflow illisibles : {type(exc).__name__}: {exc}"
    try:
        module = importlib.import_module("mlflow")
    except Exception as exc:
        return None, f"Import mlflow impossible : {type(exc).__name__}: {exc}"
    if not hasattr(module, "start_run"):
        return None, "Le module mlflow importé ne semble pas être le paquet officiel."
    return module, None


def _normalize_mlflow_params(args: Mapping[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for key in sorted(args):
        value = args[key]
        if key == "save_dir" or value is None:
            continue
        if isinstance(value, bool):
            params[f"train_{key}"] = value
        elif isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                continue
            params[f"train_{key}"] = value
        elif isinstance(value, str):
            params[f"train_{key}"] = value
        else:
            params[f"train_{key}"] = json.dumps(
                value, ensure_ascii=False, sort_keys=True
            )
    return params


def _normalize_mlflow_metrics(
    metrics: Mapping[str, Any],
) -> dict[str, float]:
    flattened: dict[str, float] = {
        "epochs_completed": float(metrics["epochs_completed"])
    }
    duration = metrics.get("duration_seconds")
    if isinstance(duration, (int, float)):
        flattened["duration_seconds"] = float(duration)
    for prefix in ("best", "final"):
        block = metrics.get(prefix) or {}
        for field in ("epoch", *METRIC_FIELDS):
            value = block.get(field)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                flattened[f"{prefix}_{field}"] = float(value)
    return flattened


def _mlflow_tags(
    *,
    run_name: str,
    run_path: str,
    params: PipelineParams,
    dataset_state: Mapping[str, Any],
    git_state: Mapping[str, Any],
    repo_root: Path,
) -> dict[str, str]:
    tags: dict[str, str] = {
        "params_file": _portable_path(params.source_path, repo_root),
        "params_sha256": params.sha256,
        "yolo_run_name": run_name,
        "yolo_run_dir": run_path,
    }
    commit = git_state.get("commit")
    if commit:
        tags["git_commit"] = str(commit)
    branch = git_state.get("branch")
    if branch:
        tags["git_branch"] = str(branch)
    if git_state.get("dirty") is not None:
        tags["git_dirty"] = "true" if git_state["dirty"] else "false"
    for key in (
        "dataset",
        "data_yaml_sha256",
        "manifest",
        "manifest_sha256",
        "provenance_sha256",
    ):
        value = dataset_state.get(key)
        if value:
            tags[key] = str(value)
    return tags


def _log_to_mlflow(
    module: Any,
    *,
    tracking_uri: str,
    experiment: str,
    run_name: str,
    existing_run_id: str | None,
    params: Mapping[str, Any],
    tags: Mapping[str, str],
    metrics: Mapping[str, float],
    artifacts: list[dict[str, Any]],
    run_dir: Path,
    artifact_root: str = "yolo_run",
) -> str | None:
    module.set_tracking_uri(tracking_uri)
    if not existing_run_id:
        module.set_experiment(experiment)
    start_kwargs: dict[str, Any] = {}
    if existing_run_id:
        start_kwargs["run_id"] = existing_run_id
    else:
        start_kwargs["run_name"] = run_name
    with module.start_run(**start_kwargs) as active:
        if params:
            module.log_params(dict(params))
        if metrics:
            module.log_metrics(dict(metrics))
        if tags:
            module.set_tags(dict(tags))
        for artifact in artifacts:
            relative = Path(str(artifact["path"]))
            parent = relative.parent.as_posix()
            artifact_path = (
                artifact_root if parent == "." else f"{artifact_root}/{parent}"
            )
            module.log_artifact(
                str(run_dir / relative),
                artifact_path=artifact_path,
            )
        info = getattr(active, "info", None)
        run_id = getattr(info, "run_id", None)
        if not run_id and hasattr(module, "active_run"):
            active_run = module.active_run()
            info = getattr(active_run, "info", None)
            run_id = getattr(info, "run_id", None)
    return str(run_id) if run_id else None


def log_experiment(
    run_dir: str | Path,
    *,
    params_path: str | Path | None = None,
    tracking_dir: str | Path | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment: str | None = None,
    disable_mlflow: bool = False,
    mlflow_module: Any | None = None,
    repo_root: str | Path | None = None,
    now: str | None = None,
) -> dict[str, Any]:
    """Enregistre une exécution YOLO en JSON local et, si configuré, MLflow.

    L'écriture locale est toujours effectuée. Si MLflow est demandé mais
    indisponible ou en erreur, ``mlflow.status`` vaut ``unavailable`` ou
    ``failed`` et ``experiment_exit_code`` renvoie 1.
    """
    root = Path(repo_root).expanduser().resolve() if repo_root else ROOT
    params = load_params(params_path or DEFAULT_PARAMS_FILE)
    run = Path(run_dir).expanduser().resolve()

    if tracking_dir is not None:
        target_dir = Path(tracking_dir).expanduser().resolve()
    else:
        resolved = params.path("experiments.tracking_dir")
        if resolved is None:
            raise ExperimentError("experiments.tracking_dir est obligatoire.")
        target_dir = resolved

    experiment_name = (
        mlflow_experiment
        if mlflow_experiment is not None
        else str(params.value("experiments.mlflow_experiment"))
    )
    if not experiment_name.strip():
        raise ExperimentError("Le nom d'expérience MLflow ne peut pas être vide.")

    if disable_mlflow:
        tracking_uri: str | None = None
    elif mlflow_tracking_uri is not None:
        tracking_uri = mlflow_tracking_uri.strip() or None
    else:
        configured = params.value("experiments.mlflow_tracking_uri")
        tracking_uri = str(configured).strip() if configured else None
        if tracking_uri is None:
            env_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
            tracking_uri = env_uri or None

    parsed = read_yolo_run(run)
    artifacts = collect_artifacts(run)
    metrics = {
        "epochs_completed": parsed["epochs_completed"],
        "duration_seconds": parsed["duration_seconds"],
        "best": parsed["best"],
        "final": parsed["final"],
    }
    args = parsed["args"]
    dataset_state = _resolve_dataset_state(args, params, root)
    git_state = collect_git_state(root)
    portable_run = _portable_path(run, root)
    record_path, previous = _record_path_for(
        target_dir, run.name, portable_run
    )

    existing_run_id = None
    if previous is not None:
        previous_mlflow = previous.get("mlflow") or {}
        if previous_mlflow.get("status") == "logged":
            raw_id = previous_mlflow.get("run_id")
            existing_run_id = str(raw_id) if raw_id else None

    mlflow_state: dict[str, Any] = {
        "status": "disabled",
        "tracking_uri": tracking_uri,
        "experiment": experiment_name,
        "run_id": existing_run_id,
        "error": None,
    }
    if tracking_uri is not None:
        if mlflow_module is not None:
            module, import_error = mlflow_module, None
        else:
            module, import_error = _import_mlflow()
        if module is None:
            mlflow_state.update(status="unavailable", error=import_error)
        else:
            try:
                run_id = _log_to_mlflow(
                    module,
                    tracking_uri=tracking_uri,
                    experiment=experiment_name,
                    run_name=run.name,
                    existing_run_id=existing_run_id,
                    params=_normalize_mlflow_params(args),
                    tags=_mlflow_tags(
                        run_name=run.name,
                        run_path=portable_run,
                        params=params,
                        dataset_state=dataset_state,
                        git_state=git_state,
                        repo_root=root,
                    ),
                    metrics=_normalize_mlflow_metrics(metrics),
                    artifacts=artifacts,
                    run_dir=run,
                )
                mlflow_state.update(
                    status="logged",
                    run_id=run_id or existing_run_id,
                    error=None,
                )
            except Exception as exc:
                LOGGER.warning(
                    "Échec de l'envoi MLflow pour %s : %s", run, exc
                )
                mlflow_state.update(
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                )

    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "logged_at": now or _utc_now(),
        "record_file": _portable_path(record_path, root),
        "run": {
            "name": run.name,
            "path": portable_run,
            "args": args,
            "metrics": metrics,
            "artifacts": artifacts,
        },
        "config": {
            "file": _portable_path(params.source_path, root),
            "sha256": params.sha256,
            "effective": params.effective_data(),
        },
        "dataset": dataset_state,
        "git": git_state,
        "mlflow": mlflow_state,
    }
    _write_record(record_path, record)
    return record


def _sensor_mlflow_metrics(report: Mapping[str, Any]) -> dict[str, float]:
    flattened: dict[str, float] = {}
    metrics = report.get("metrics")
    if not isinstance(metrics, Mapping):
        return flattened
    for split in ("train", "valid", "test"):
        block = metrics.get(split)
        if not isinstance(block, Mapping):
            continue
        for field in (
            "accuracy",
            "balanced_accuracy",
            "f1_late",
            "roc_auc",
            "majority_baseline_accuracy",
        ):
            value = block.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                number = float(value)
                if math.isfinite(number):
                    flattened[f"{split}_{field}"] = number
    return flattened


def _sensor_mlflow_params(report: Mapping[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    task = report.get("task")
    if task:
        params["task"] = str(task)
    name = report.get("name")
    if name:
        if task == "phase_sequence_classification":
            params["sequence_name"] = str(name)
        else:
            params["baseline_name"] = str(name)
    config = report.get("config")
    if isinstance(config, Mapping):
        for key in (
            "early_fraction",
            "late_fraction",
            "seed",
            "split_seed",
            "max_iter",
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
            "device",
        ):
            value = config.get(key)
            if isinstance(value, (int, float, str, bool)):
                params[key] = value
        ratios = config.get("ratios")
        if isinstance(ratios, Mapping):
            for split in ("train", "valid", "test"):
                value = ratios.get(split)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    params[f"split_ratio_{split}"] = float(value)
    dataset = report.get("dataset")
    if isinstance(dataset, Mapping):
        for key in (
            "runs_total",
            "runs_used",
            "runs_skipped",
            "windows_selected",
            "windows_early",
            "windows_late",
            "sequences_selected",
            "sequences_early",
            "sequences_late",
            "windows_in_sequences",
            "features",
        ):
            value = dataset.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                params[f"dataset_{key}"] = value
    return params


def log_sensor_experiment(
    report_path: str | Path,
    *,
    params_path: str | Path | None = None,
    tracking_dir: str | Path | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment: str | None = None,
    disable_mlflow: bool = False,
    mlflow_module: Any | None = None,
    repo_root: str | Path | None = None,
    now: str | None = None,
) -> dict[str, Any]:
    """Enregistre un rapport capteurs en JSON local et, si configuré, MLflow.

    Un nouvel appel sur le même rapport met à jour l'enregistrement local et
    reprend l'exécution MLflow précédente si elle avait réussi. Une erreur
    MLflow est consignée sans empêcher l'écriture locale ; le code de sortie
    associé est fourni par :func:`experiment_exit_code`.
    """
    root = Path(repo_root).expanduser().resolve() if repo_root else ROOT
    params = load_params(params_path or DEFAULT_PARAMS_FILE)
    report = Path(report_path).expanduser().resolve()
    if not report.is_file():
        raise ExperimentError(f"Rapport capteurs introuvable : {report}")
    try:
        payload = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExperimentError(
            f"Rapport capteurs illisible : {report} ({exc})"
        ) from exc
    if not isinstance(payload, dict):
        raise ExperimentError(
            f"Rapport capteurs invalide (objet attendu) : {report}"
        )
    run_name = payload.get("name")
    if not isinstance(run_name, str) or not run_name.strip():
        run_name = report.stem

    if tracking_dir is not None:
        target_dir = Path(tracking_dir).expanduser().resolve()
    else:
        resolved = params.path("sensors.tracking_dir")
        if resolved is None:
            raise ExperimentError("sensors.tracking_dir est obligatoire.")
        target_dir = resolved

    experiment_name = (
        mlflow_experiment
        if mlflow_experiment is not None
        else str(params.value("sensors.mlflow_experiment") or "")
    )
    if not experiment_name.strip():
        raise ExperimentError("Le nom d'expérience MLflow ne peut pas être vide.")

    if disable_mlflow:
        tracking_uri: str | None = None
    elif mlflow_tracking_uri is not None:
        tracking_uri = mlflow_tracking_uri.strip() or None
    else:
        configured = params.value("sensors.mlflow_tracking_uri")
        tracking_uri = str(configured).strip() if configured else None
        if tracking_uri is None:
            env_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
            tracking_uri = env_uri or None

    git_state = collect_git_state(root)
    portable_report = _portable_path(report, root)
    record_path, previous = _record_path_for(target_dir, run_name, portable_report)

    existing_run_id = None
    if previous is not None:
        previous_mlflow = previous.get("mlflow") or {}
        if previous_mlflow.get("status") == "logged":
            raw_id = previous_mlflow.get("run_id")
            existing_run_id = str(raw_id) if raw_id else None

    metrics = _sensor_mlflow_metrics(payload)
    mlflow_params = _sensor_mlflow_params(payload)
    tags: dict[str, str] = {
        "pipeline": "sensors",
        "sensor_run_name": run_name,
        "sensor_report": portable_report,
        "params_file": _portable_path(params.source_path, root),
        "params_sha256": params.sha256,
    }
    task = payload.get("task")
    if task:
        tags["sensor_task"] = str(task)
    provenance = payload.get("provenance")
    if isinstance(provenance, Mapping):
        manifest_sha = provenance.get("ae_cache_manifest_sha256")
        if manifest_sha:
            tags["ae_cache_manifest_sha256"] = str(manifest_sha)
    commit = git_state.get("commit")
    if commit:
        tags["git_commit"] = str(commit)
    branch = git_state.get("branch")
    if branch:
        tags["git_branch"] = str(branch)
    if git_state.get("dirty") is not None:
        tags["git_dirty"] = "true" if git_state["dirty"] else "false"

    artifacts = [
        {
            "path": report.name,
            "kind": "sensor_report",
            "sha256": _sha256_file(report),
            "bytes": report.stat().st_size,
        }
    ]
    mlflow_state: dict[str, Any] = {
        "status": "disabled",
        "tracking_uri": tracking_uri,
        "experiment": experiment_name,
        "run_id": existing_run_id,
        "error": None,
    }
    if tracking_uri is not None:
        if mlflow_module is not None:
            module, import_error = mlflow_module, None
        else:
            module, import_error = _import_mlflow()
        if module is None:
            mlflow_state.update(status="unavailable", error=import_error)
        else:
            try:
                run_id = _log_to_mlflow(
                    module,
                    tracking_uri=tracking_uri,
                    experiment=experiment_name,
                    run_name=run_name,
                    existing_run_id=existing_run_id,
                    params=mlflow_params,
                    tags=tags,
                    metrics=metrics,
                    artifacts=artifacts,
                    run_dir=report.parent,
                    artifact_root="sensor_report",
                )
                mlflow_state.update(
                    status="logged",
                    run_id=run_id or existing_run_id,
                    error=None,
                )
            except Exception as exc:
                LOGGER.warning(
                    "Échec de l'envoi MLflow pour %s : %s", report, exc
                )
                mlflow_state.update(
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                )

    dataset_summary: dict[str, Any] = {}
    dataset = payload.get("dataset")
    if isinstance(dataset, Mapping):
        for key in (
            "runs_total",
            "runs_used",
            "runs_skipped",
            "windows_selected",
            "windows_early",
            "windows_late",
            "sequences_selected",
            "sequences_early",
            "sequences_late",
            "windows_in_sequences",
            "features",
            "specimens",
            "conditions",
        ):
            if key in dataset:
                dataset_summary[key] = dataset[key]
    if task == "phase_sequence_classification":
        run_type = "sensor_sequence"
    elif task == "phase_classification":
        run_type = "sensor_baseline"
    else:
        run_type = "sensor_experiment"
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "logged_at": now or _utc_now(),
        "record_file": _portable_path(record_path, root),
        "run": {
            "name": run_name,
            "type": run_type,
            "task": task,
            "path": portable_report,
            "report_sha256": _sha256_file(report),
            "metrics": metrics,
            "artifacts": artifacts,
        },
        "config": {
            "file": _portable_path(params.source_path, root),
            "sha256": params.sha256,
            "effective": params.effective_data(),
        },
        "dataset": dataset_summary,
        "provenance": payload.get("provenance"),
        "git": git_state,
        "mlflow": mlflow_state,
    }
    _write_record(record_path, record)
    return record


def mlflow_tracking_ok(record: Mapping[str, Any]) -> bool:
    """Vrai si MLflow n'était pas demandé ou si l'envoi a réussi."""
    status = str((record.get("mlflow") or {}).get("status", "failed"))
    return status in MLFLOW_OK_STATUSES


def experiment_exit_code(record: Mapping[str, Any]) -> int:
    return 0 if mlflow_tracking_ok(record) else 1


def load_experiment_records(
    tracking_dir: str | Path,
) -> list[dict[str, Any]]:
    """Charge les enregistrements JSON locaux triés par run puis date."""
    directory = Path(tracking_dir).expanduser().resolve()
    if not directory.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        record = _read_record(path)
        if not record.get("record_file"):
            record["record_file"] = _portable_path(path, ROOT)
        records.append(record)
    records.sort(
        key=lambda item: (
            str((item.get("run") or {}).get("name", "")),
            str(item.get("logged_at", "")),
        )
    )
    return records


def _format_metric_block(label: str, block: Mapping[str, Any]) -> str:
    def fmt(value: Any, digits: int = 4) -> str:
        if isinstance(value, (int, float)):
            return f"{float(value):.{digits}f}"
        return "n/a"

    return (
        f"  {label:6s} : époque={block.get('epoch', 'n/a')} "
        f"precision={fmt(block.get('precision'))} "
        f"recall={fmt(block.get('recall'))} "
        f"mAP50={fmt(block.get('map50'))} "
        f"mAP50-95={fmt(block.get('map50_95'))}"
    )


def format_experiment_record(record: Mapping[str, Any]) -> str:
    """Rendu texte d'un enregistrement d'expérience."""
    run = record.get("run") or {}
    metrics = run.get("metrics") or {}
    git = record.get("git") or {}
    dataset = record.get("dataset") or {}
    mlflow = record.get("mlflow") or {}
    config = record.get("config") or {}
    lines = [
        "=" * 68,
        "EXPÉRIENCE YOLO - AEROSENSE ML",
        "=" * 68,
        f"Run           : {run.get('name')}",
        f"Dossier       : {run.get('path')}",
        f"Enregistré le : {record.get('logged_at')}",
        f"Fichier       : {record.get('record_file')}",
        "",
        "Métriques :",
        _format_metric_block("best", metrics.get("best") or {}),
        _format_metric_block("final", metrics.get("final") or {}),
        f"  Époques       : {metrics.get('epochs_completed')}",
        f"  Durée (s)     : {metrics.get('duration_seconds')}",
        "",
        "Traçabilité :",
        f"  Git commit    : {git.get('commit') or 'indisponible'}"
        + (
            " (dépôt sale)"
            if git.get("dirty")
            else " (dépôt propre)" if git.get("dirty") is False else ""
        ),
        f"  Git branche   : {git.get('branch') or 'n/a'}",
        f"  Params        : {config.get('file')} ({config.get('sha256')})",
        f"  Dataset       : {dataset.get('dataset')}",
        f"  data.yaml SHA : {dataset.get('data_yaml_sha256')}",
        f"  Manifeste SHA : {dataset.get('manifest_sha256')}",
        "",
        "Artefacts :",
    ]
    artifacts = run.get("artifacts") or []
    if not artifacts:
        lines.append("  (aucun)")
    for artifact in artifacts:
        lines.append(
            f"  {artifact.get('path'):24s} {artifact.get('size_bytes')} octets "
            f"sha256={artifact.get('sha256')}"
        )
    lines.extend(
        [
            "",
            "MLflow :",
            f"  Statut        : {mlflow.get('status')}",
            f"  URI           : {mlflow.get('tracking_uri')}",
            f"  Expérience    : {mlflow.get('experiment')}",
            f"  Run ID        : {mlflow.get('run_id')}",
        ]
    )
    if mlflow.get("error"):
        lines.append(f"  Erreur        : {mlflow.get('error')}")
    return "\n".join(lines)


def format_experiment_list(
    records: list[Mapping[str, Any]],
    *,
    tracking_dir: str | Path | None = None,
) -> str:
    """Rendu texte de la liste des expériences enregistrées."""
    if not records:
        location = f" dans {tracking_dir}" if tracking_dir else ""
        return f"Aucune expérience enregistrée{location}."
    lines = [
        "=" * 92,
        "EXPÉRIENCES ENREGISTRÉES - AEROSENSE ML",
        "=" * 92,
        (
            f"{'RUN':<28} {'BEST mAP50-95':>14} {'FINAL mAP50':>12} "
            f"{'GIT':<10} {'MLFLOW':<12} {'DATE':<20}"
        ),
        "-" * 92,
    ]
    for record in records:
        run = record.get("run") or {}
        metrics = run.get("metrics") or {}
        best_map = (metrics.get("best") or {}).get("map50_95")
        final_map = (metrics.get("final") or {}).get("map50")
        git = record.get("git") or {}
        commit = str(git.get("commit") or "n/a")[:8]
        if git.get("dirty"):
            commit += "*"
        mlflow = record.get("mlflow") or {}
        lines.append(
            f"{str(run.get('name', '?')):<28} "
            f"{(f'{float(best_map):.4f}' if isinstance(best_map, (int, float)) else 'n/a'):>14} "
            f"{(f'{float(final_map):.4f}' if isinstance(final_map, (int, float)) else 'n/a'):>12} "
            f"{commit:<10} {str(mlflow.get('status', '?')):<12} "
            f"{str(record.get('logged_at', '')):<20}"
        )
    lines.append("")
    lines.append(f"Total : {len(records)} expérience(s).")
    lines.append("(* = dépôt sale au moment de l'enregistrement)")
    return "\n".join(lines)
