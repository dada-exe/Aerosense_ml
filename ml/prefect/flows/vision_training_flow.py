"""Flux Prefect de l'entraînement YOLO paramétré et de son suivi.

Le flux enchaîne :

1. ``plan-training`` : validation de ``params.yaml`` (section ``training``)
   et prédiction du dossier de sortie, sans rien écrire ;
2. ``execute-training`` : lancement réel d'Ultralytics (ou reprise depuis un
   checkpoint ``last.pt``) uniquement si ``execute=True`` ;
3. ``log-experiment`` : enregistrement automatique via
   :func:`ml.prefect.mlflow_utils.tracker.log_experiment` (JSON local
   toujours écrit, MLflow optionnel).

Sans ``execute=True``, les étapes d'exécution et de journalisation sont
ignorées : la commande reste une simple planification. Comme pour le flux
de préparation, si Prefect n'est pas installé, le même déroulé s'exécute
séquentiellement en mode local (testable sans serveur Prefect).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.prefect.mlflow_utils import tracker as tracker_module  # noqa: E402
from ml.prefect.vision import training as training_module  # noqa: E402
from ml.prefect.vision.params import (  # noqa: E402
    ParamsError,
    PipelineParams,
    load_params,
)

try:  # pragma: no cover - dépend de l'environnement d'exécution
    from prefect import flow, task

    PREFECT_AVAILABLE = True
except ImportError:  # mode local sans Prefect
    PREFECT_AVAILABLE = False

    def _local_decorator(*args: Any, **kwargs: Any) -> Callable[..., Any]:
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
            return func

        return decorate

    flow = _local_decorator  # type: ignore[assignment]
    task = _local_decorator  # type: ignore[assignment]


LOGGER = logging.getLogger(__name__)
DEFAULT_PARAMS_PATH = ROOT / "params.yaml"
STAGE_ORDER = ("plan-training", "execute-training", "log-experiment")


class TrainingFlowError(RuntimeError):
    """Échec bloquant d'une étape du flux d'entraînement."""

    def __init__(self, report: dict[str, Any]) -> None:
        self.report = report
        failed = report.get("failed_stage") or "inconnue"
        super().__init__(
            f"Flux d'entraînement en échec à l'étape {failed} "
            f"(code {report.get('exit_code', 1)})."
        )


def _stage(
    name: str,
    status: str,
    exit_code: int,
    summary: str,
    *,
    details: dict[str, Any] | None = None,
    outputs: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "stage": name,
        "status": status,
        "exit_code": int(exit_code),
        "summary": summary,
        "details": details or {},
        "outputs": outputs or {},
    }


def _stage_error(
    name: str, exc: BaseException, *, exit_code: int = 1
) -> dict[str, Any]:
    message = f"{type(exc).__name__}: {exc}"
    return _stage(
        name,
        "error",
        exit_code,
        message,
        details={"error_type": type(exc).__name__, "errors": [message]},
    )


def _resolve_params_path(params_path: str | Path | None) -> Path:
    if params_path is None:
        return DEFAULT_PARAMS_PATH
    return Path(params_path).expanduser()


def _log_stage(result: dict[str, Any]) -> None:
    LOGGER.info(
        "vision_training stage=%s status=%s exit_code=%s summary=%s",
        result.get("stage"),
        result.get("status"),
        result.get("exit_code"),
        result.get("summary"),
    )


def _invoke_stage(
    name: str,
    stage_function: Callable[..., dict[str, Any]],
    *args: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    try:
        return stage_function(*args, **kwargs)
    except Exception as exc:  # garde-fou pour le mode local et le CLI
        return _stage_error(name, exc)


# ----------------------------------------------------------------------
# Tâches du flux d'entraînement
# ----------------------------------------------------------------------
@task(name="plan-training")
def plan_training_task(
    params_path: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Valide la configuration et expose le plan sans lancer YOLO."""
    try:
        params = load_params(params_path)
        plan = training_module.plan_training(params, overrides=overrides)
    except (
        training_module.TrainingError,
        ParamsError,
        FileNotFoundError,
        OSError,
        ValueError,
    ) as exc:
        return _stage_error("plan-training", exc, exit_code=2)

    config = plan.config
    plan_text = training_module.format_training_plan(plan)
    mode = "reprise" if plan.resumed else "nouvel entraînement"
    return _stage(
        "plan-training",
        "ok",
        0,
        f"mode={mode}, cible={plan.run_dir}",
        details={
            "plan_text": plan_text,
            "resumed": plan.resumed,
            "run_dir": plan.run_dir.as_posix(),
            "resume_checkpoint": (
                plan.resume_checkpoint.as_posix()
                if plan.resume_checkpoint is not None
                else None
            ),
            "epochs": config.epochs,
            "name": config.name,
            "model": config.model,
            "warnings": list(plan.warnings),
        },
        outputs={"run_dir": plan.run_dir.as_posix()},
    )


@task(name="execute-training")
def execute_training_task(
    params_path: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Lance réellement l'entraînement (ou la reprise) via Ultralytics."""
    try:
        params = load_params(params_path)
        plan = training_module.plan_training(params, overrides=overrides)
        run_dir = training_module.execute_training(plan)
    except (
        training_module.TrainingError,
        ParamsError,
        FileNotFoundError,
        OSError,
        ValueError,
    ) as exc:
        return _stage_error("execute-training", exc, exit_code=1)

    return _stage(
        "execute-training",
        "ok",
        0,
        f"Entraînement terminé : {run_dir}",
        details={
            "resumed": plan.resumed,
            "run_dir": run_dir.as_posix(),
            "resume_checkpoint": (
                plan.resume_checkpoint.as_posix()
                if plan.resume_checkpoint is not None
                else None
            ),
        },
        outputs={"run_dir": run_dir.as_posix()},
    )


@task(name="log-experiment")
def log_experiment_task(
    params_path: str,
    run_dir: str,
    tracking_dir: str | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment: str | None = None,
    disable_mlflow: bool = False,
) -> dict[str, Any]:
    """Enregistre le run produit en JSON local et, si demandé, dans MLflow."""
    try:
        record = tracker_module.log_experiment(
            run_dir,
            params_path=params_path,
            tracking_dir=tracking_dir,
            mlflow_tracking_uri=mlflow_tracking_uri,
            mlflow_experiment=mlflow_experiment,
            disable_mlflow=disable_mlflow,
        )
    except (
        tracker_module.ExperimentError,
        ParamsError,
        FileNotFoundError,
        OSError,
        ValueError,
    ) as exc:
        return _stage_error("log-experiment", exc, exit_code=1)

    mlflow_ok = tracker_module.mlflow_tracking_ok(record)
    mlflow = record.get("mlflow") or {}
    record_file = str(record.get("record_file") or "")
    errors: list[str] = []
    if not mlflow_ok and mlflow.get("error"):
        errors.append(str(mlflow["error"]))
    return _stage(
        "log-experiment",
        "ok" if mlflow_ok else "failed",
        0 if mlflow_ok else 1,
        f"JSON local : {record_file} ; MLflow : {mlflow.get('status')}",
        details={
            "record": record,
            "errors": errors,
            "mlflow_status": mlflow.get("status"),
            "mlflow_run_id": mlflow.get("run_id"),
        },
        outputs={"record": record_file},
    )


# ----------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------
def _build_report(
    params: PipelineParams,
    *,
    execute: bool,
    stages: list[dict[str, Any]],
    failed_stage: str | None,
    exit_code: int,
    plan_text: str,
    record: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "ok": failed_stage is None,
        "exit_code": exit_code,
        "orchestrator": "prefect" if PREFECT_AVAILABLE else "local",
        "params_file": params.source_path.as_posix(),
        "params_sha256": params.sha256,
        "execute": bool(execute),
        "plan_text": plan_text,
        "record": record,
        "stages": stages,
        "failed_stage": failed_stage,
        "stage_order": list(STAGE_ORDER),
    }


def run_training_workflow(
    params_path: str | Path | None = None,
    *,
    execute: bool = False,
    overrides: Mapping[str, Any] | None = None,
    tracking_dir: str | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment: str | None = None,
    disable_mlflow: bool = False,
) -> dict[str, Any]:
    """Exécute le déroulé plan -> entraînement -> journalisation.

    Retourne un rapport sérialisable, y compris en cas d'échec, sans lever
    pour les erreurs métier (le flux Prefect lève :class:`TrainingFlowError`).
    """
    resolved = _resolve_params_path(params_path)
    params = load_params(resolved)
    resolved_text = str(params.source_path)
    overrides_dict = dict(overrides or {})

    stages: list[dict[str, Any]] = []
    plan_stage = _invoke_stage(
        "plan-training",
        plan_training_task,
        resolved_text,
        overrides=overrides_dict,
    )
    stages.append(plan_stage)
    _log_stage(plan_stage)
    plan_text = str((plan_stage.get("details") or {}).get("plan_text") or "")
    if plan_stage["status"] not in {"ok", "skipped"}:
        return _build_report(
            params,
            execute=execute,
            stages=stages,
            failed_stage="plan-training",
            exit_code=int(plan_stage.get("exit_code", 2)) or 2,
            plan_text=plan_text,
            record=None,
        )

    if not execute:
        skipped_execute = _stage(
            "execute-training",
            "skipped",
            0,
            "Mode planification : aucun entraînement lancé.",
        )
        skipped_log = _stage(
            "log-experiment",
            "skipped",
            0,
            "Aucun entraînement exécuté : pas d'enregistrement.",
        )
        stages.extend([skipped_execute, skipped_log])
        _log_stage(skipped_execute)
        _log_stage(skipped_log)
        return _build_report(
            params,
            execute=False,
            stages=stages,
            failed_stage=None,
            exit_code=0,
            plan_text=plan_text,
            record=None,
        )

    execute_stage = _invoke_stage(
        "execute-training",
        execute_training_task,
        resolved_text,
        overrides=overrides_dict,
    )
    stages.append(execute_stage)
    _log_stage(execute_stage)
    if execute_stage["status"] not in {"ok", "skipped"}:
        return _build_report(
            params,
            execute=True,
            stages=stages,
            failed_stage="execute-training",
            exit_code=int(execute_stage.get("exit_code", 1)) or 1,
            plan_text=plan_text,
            record=None,
        )

    run_dir = str((execute_stage.get("outputs") or {}).get("run_dir") or "")
    log_stage = _invoke_stage(
        "log-experiment",
        log_experiment_task,
        resolved_text,
        run_dir,
        tracking_dir=tracking_dir,
        mlflow_tracking_uri=mlflow_tracking_uri,
        mlflow_experiment=mlflow_experiment,
        disable_mlflow=disable_mlflow,
    )
    stages.append(log_stage)
    _log_stage(log_stage)
    record = (log_stage.get("details") or {}).get("record")
    if not isinstance(record, dict):
        record = None
    if log_stage["status"] not in {"ok", "skipped"}:
        return _build_report(
            params,
            execute=True,
            stages=stages,
            failed_stage="log-experiment",
            exit_code=int(log_stage.get("exit_code", 1)) or 1,
            plan_text=plan_text,
            record=record,
        )
    return _build_report(
        params,
        execute=True,
        stages=stages,
        failed_stage=None,
        exit_code=0,
        plan_text=plan_text,
        record=record,
    )


@flow(name="aerosense-vision-training")
def vision_training_flow(
    params_path: str | None = None,
    execute: bool = False,
    overrides: dict[str, Any] | None = None,
    tracking_dir: str | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment: str | None = None,
    disable_mlflow: bool = False,
) -> dict[str, Any]:
    """Flux Prefect principal d'entraînement YOLO (plan + exécution + suivi)."""
    report = run_training_workflow(
        params_path,
        execute=execute,
        overrides=overrides,
        tracking_dir=tracking_dir,
        mlflow_tracking_uri=mlflow_tracking_uri,
        mlflow_experiment=mlflow_experiment,
        disable_mlflow=disable_mlflow,
    )
    if not report["ok"]:
        raise TrainingFlowError(report)
    return report


def format_training_report(report: Mapping[str, Any]) -> str:
    """Rendu texte du rapport de planification/entraînement."""
    lines: list[str] = []
    orchestrator = report.get("orchestrator")
    if orchestrator:
        lines.append(f"Orchestrateur : {orchestrator}")
    plan_text = str(report.get("plan_text") or "")
    if plan_text:
        lines.append(plan_text)

    execute = bool(report.get("execute"))
    stages = {str(item.get("stage")): item for item in report.get("stages", [])}
    plan_stage = stages.get("plan-training") or {}
    if plan_stage and plan_stage.get("status") not in {"ok", "skipped"}:
        lines.append(f"ERREUR : {plan_stage.get('summary', '')}")
        return "\n".join(lines)
    if not execute:
        lines.append("")
        lines.append("Mode planification : aucun entraînement lancé.")
        lines.append(
            "Relancer avec --execute pour démarrer réellement "
            "l'entraînement et enregistrer l'expérience."
        )
        return "\n".join(lines)

    execute_stage = stages.get("execute-training") or {}
    log_stage = stages.get("log-experiment") or {}
    record = report.get("record")
    if execute_stage and execute_stage.get("status") != "ok":
        lines.append("")
        lines.append(f"ERREUR : {execute_stage.get('summary', '')}")
    elif execute_stage:
        lines.append("")
        lines.append(str(execute_stage.get("summary", "")))

    if record and isinstance(record, Mapping):
        lines.append("")
        lines.append(tracker_module.format_experiment_record(record))
        if log_stage and log_stage.get("status") != "ok":
            lines.append(
                "\nAVERTISSEMENT : enregistrement local effectué, mais "
                "MLflow n'a pas pu être mis à jour."
            )
            lines.append(
                "Vérifiez l'installation du paquet mlflow et l'URI "
                f"({(record.get('mlflow') or {}).get('tracking_uri')})."
            )
    elif log_stage and log_stage.get("status") not in {"ok", "skipped"}:
        lines.append("")
        lines.append(
            "AVERTISSEMENT : entraînement terminé, mais enregistrement de "
            f"l'expérience impossible : {log_stage.get('summary', '')}"
        )
    return "\n".join(lines)


__all__ = [
    "PREFECT_AVAILABLE",
    "STAGE_ORDER",
    "TrainingFlowError",
    "execute_training_task",
    "format_training_report",
    "log_experiment_task",
    "plan_training_task",
    "run_training_workflow",
    "vision_training_flow",
]
