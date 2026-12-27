"""Flux Prefect du pipeline vision de préparation et d'audit.

Le flux enchaîne les étapes non destructives du pipeline vision en lisant
leurs paramètres dans ``params.yaml`` :

1. ``validate-annotations`` : validation structurelle YOLO ;
2. ``detect-anomalies`` : détection géométrique et export CSV ;
3. ``build-grouping`` : groupes physiques, quasi-doublons et conflits ;
4. ``build-split-manifest`` : manifeste de split déterministe sans fuite ;
5. ``check-split-manifest`` : contrôle de fuite du manifeste produit ;
6. ``audit-dataset`` : audit des distributions et transitions ;
7. ``review-annotations`` : file de revue et journal de correction ;
8. ``build-dataset`` : matérialisation **optionnelle** d'une nouvelle
   version, uniquement si une cible est explicitement configurée dans
   ``params.yaml`` ou fournie au flux.

Aucun dataset historique (``v1`` / ``v2``) n'est modifié et ``v3`` n'est
jamais créé implicitement. Le flux s'arrête dès qu'une étape échoue.

Si Prefect est installé (image Docker ``ml``), les fonctions sont
décorées avec ``@flow`` / ``@task`` et journalisées dans Prefect. Sinon,
le même pipeline s'exécute séquentiellement en mode local, ce qui permet
de l'utiliser et de le tester sans serveur Prefect.
"""

from __future__ import annotations

import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.prefect.vision.annotation_review import (  # noqa: E402
    DETECTOR_THRESHOLD_KEYS,
    AnnotationReviewError,
    build_annotation_review,
    export_review_reports,
)
from ml.prefect.vision.annotation_validator import AnnotationValidator  # noqa: E402
from ml.prefect.vision.anomaly_detector import AnnotationAnomalyDetector  # noqa: E402
from ml.prefect.vision.dataset_audit import (  # noqa: E402
    DatasetAuditError,
    audit_dataset,
    audit_errors,
    export_audit_reports,
)
from ml.prefect.vision.dataset_builder import (  # noqa: E402
    DatasetBuildError,
    build_dataset,
    build_errors,
    resolve_build_target,
)
from ml.prefect.vision.grouping import (  # noqa: E402
    GroupingError,
    build_grouping,
    export_grouping_reports,
)
from ml.prefect.vision.params import PipelineParams, load_params  # noqa: E402
from ml.prefect.vision.split_builder import (  # noqa: E402
    GroupingMetadataError,
    SplitError,
    SplitParameters,
    build_split_manifest,
    export_split_manifest,
    read_manifest,
    validate_manifest,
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
DEFAULT_PARAMS_PATH = Path(__file__).resolve().parents[3] / "params.yaml"
STATUS_LABELS = {
    "ok": "OK",
    "failed": "ECHEC",
    "error": "ERREUR",
    "skipped": "IGNORE",
}
STAGE_ORDER = (
    "validate-annotations",
    "detect-anomalies",
    "build-grouping",
    "build-split-manifest",
    "check-split-manifest",
    "audit-dataset",
    "review-annotations",
    "build-dataset",
)


class VisionPipelineError(RuntimeError):
    """Échec bloquant d'une étape du pipeline vision."""

    def __init__(self, report: dict[str, Any]) -> None:
        self.report = report
        failed = report.get("failed_stage") or "inconnue"
        super().__init__(
            f"Pipeline vision en échec à l'étape {failed} "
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


def _stage_error(name: str, exc: BaseException) -> dict[str, Any]:
    message = f"{type(exc).__name__}: {exc}"
    return _stage(
        name,
        "error",
        2,
        message,
        details={"error_type": type(exc).__name__, "errors": [message]},
    )


def _require_path(params: PipelineParams, key: str) -> Path:
    path = params.path(key)
    if path is None:
        raise ValueError(f"paths.{key} est obligatoire.")
    return path


def _resolve_params_path(params_path: str | Path | None) -> Path:
    if params_path is None:
        return DEFAULT_PARAMS_PATH
    return Path(params_path).expanduser()


def _path_outputs(paths: dict[str, Path]) -> dict[str, str]:
    return {
        label: Path(path).resolve().as_posix()
        for label, path in sorted(paths.items())
    }


def _log_stage(result: dict[str, Any]) -> None:
    LOGGER.info(
        "vision_pipeline stage=%s status=%s exit_code=%s summary=%s",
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
# Tâches du pipeline
# ----------------------------------------------------------------------
@task(name="validate-annotations")
def validate_annotations_task(params_path: str) -> dict[str, Any]:
    try:
        params = load_params(params_path)
        dataset = _require_path(params, "paths.dataset")
        reports = AnnotationValidator(dataset).validate_dataset()
    except (FileNotFoundError, ValueError, OSError) as exc:
        return _stage_error("validate-annotations", exc)

    issues = [
        (report.split, issue)
        for report in reports
        for issue in report.issues
    ]
    errors = [
        f"{split}:{issue.file}:{issue.code} (ligne {issue.line})"
        if issue.line
        else f"{split}:{issue.file}:{issue.code}"
        for split, issue in issues
        if issue.severity == "error"
    ]
    warnings = [issue for _, issue in issues if issue.severity == "warning"]
    images = sum(report.images for report in reports)
    annotations = sum(report.annotations for report in reports)
    status = "ok" if not errors else "failed"
    return _stage(
        "validate-annotations",
        status,
        0 if status == "ok" else 1,
        (
            f"{images} images, {annotations} annotations, "
            f"{len(errors)} erreur(s) structurelle(s)."
        ),
        details={
            "images": images,
            "annotations": annotations,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "errors": errors[:20],
            "warnings": [
                f"{issue.file}:{issue.code}" for issue in warnings[:20]
            ],
        },
    )


@task(name="detect-anomalies")
def detect_anomalies_task(params_path: str) -> dict[str, Any]:
    try:
        params = load_params(params_path)
        dataset = _require_path(params, "paths.dataset")
        output = _require_path(params, "paths.anomaly_csv")
        thresholds = {
            key: float(params.value(f"anomaly_detector.{key}"))
            for key in DETECTOR_THRESHOLD_KEYS
        }
        detector = AnnotationAnomalyDetector(dataset, **thresholds)
        anomalies = detector.analyze_dataset()
        detector.export_csv(output)
    except (FileNotFoundError, ValueError, OSError) as exc:
        return _stage_error("detect-anomalies", exc)

    by_type = Counter(anomaly.anomaly_type for anomaly in anomalies)
    by_split = Counter(anomaly.split for anomaly in anomalies)
    return _stage(
        "detect-anomalies",
        "ok",
        0,
        f"{len(anomalies)} anomalie(s) géométrique(s) exportée(s).",
        details={
            "anomalies": len(anomalies),
            "by_type": dict(sorted(by_type.items())),
            "by_split": dict(sorted(by_split.items())),
        },
        outputs={"csv": output.resolve().as_posix()},
    )


@task(name="build-grouping")
def build_grouping_task(params_path: str) -> dict[str, Any]:
    try:
        params = load_params(params_path)
        dataset = _require_path(params, "paths.dataset")
        output_dir = _require_path(params, "paths.grouping_reports")
        result = build_grouping(
            dataset,
            near_duplicates_csv=params.path("paths.near_duplicates"),
            physical_groups_csv=params.path("paths.physical_groups"),
            grouping_decisions_csv=params.path("paths.grouping_decisions"),
            near_duplicate_max_distance=int(
                params.value("grouping.near_duplicate_max_distance")
            ),
            use_filename_heuristic=bool(
                params.value("grouping.use_filename_heuristic")
            ),
        )
        outputs = export_grouping_reports(result, output_dir)
    except (FileNotFoundError, ValueError, GroupingError, OSError) as exc:
        return _stage_error("build-grouping", exc)

    status = "failed" if result.error_conflicts else "ok"
    error_messages = [
        f"{conflict.code}: {conflict.message}"
        for conflict in result.error_conflicts[:20]
    ]
    return _stage(
        "build-grouping",
        status,
        0 if status == "ok" else 1,
        (
            f"{result.stats['images']} images, {result.stats['groups']} "
            f"groupe(s), {result.stats['conflicts_error']} conflit(s) "
            f"bloquant(s), {len(result.review_items)} élément(s) en revue."
        ),
        details={
            "images": result.stats["images"],
            "groups": result.stats["groups"],
            "conflicts_error": result.stats["conflicts_error"],
            "conflicts_warning": result.stats["conflicts_warning"],
            "review_items": len(result.review_items),
            "source_leaks": len(result.source_leaks),
            "errors": error_messages,
        },
        outputs=_path_outputs(outputs),
    )


@task(name="build-split-manifest")
def build_split_manifest_task(params_path: str) -> dict[str, Any]:
    try:
        params = load_params(params_path)
        dataset = _require_path(params, "paths.dataset")
        output = _require_path(params, "paths.manifest")
        summary_path = params.path("paths.summary")
        grouping = build_grouping(
            dataset,
            near_duplicates_csv=params.path("paths.near_duplicates"),
            physical_groups_csv=params.path("paths.physical_groups"),
            grouping_decisions_csv=params.path("paths.grouping_decisions"),
            near_duplicate_max_distance=int(
                params.value("grouping.near_duplicate_max_distance")
            ),
            use_filename_heuristic=bool(
                params.value("grouping.use_filename_heuristic")
            ),
        )
        parameters = SplitParameters(
            ratios=dict(params.value("split.ratios")),
            seed=int(params.value("split.seed")),
            restarts=int(params.value("split.restarts")),
            max_iterations=int(params.value("split.max_iterations")),
        )
        build = build_split_manifest(grouping, parameters)
        summary = export_split_manifest(build, output, summary_path)
    except (GroupingMetadataError, SplitError) as exc:
        return _stage(
            "build-split-manifest",
            "failed",
            1,
            str(exc),
            details={"errors": [str(exc)]},
        )
    except (
        FileNotFoundError,
        ValueError,
        GroupingError,
        OSError,
    ) as exc:
        return _stage_error("build-split-manifest", exc)

    resolved_summary = (
        Path(summary_path)
        if summary_path is not None
        else output.parent / f"{output.stem}_summary.json"
    )
    totals = build.stats["totals"]
    return _stage(
        "build-split-manifest",
        "ok",
        0,
        (
            f"{totals['images']} images, {totals['groups']} groupe(s), "
            f"score={build.score:.6f}, manifeste déterministe produit."
        ),
        details={
            "images": totals["images"],
            "groups": totals["groups"],
            "score": build.score,
            "seed": build.parameters.seed,
            "restarts": build.parameters.restarts,
            "max_iterations": build.parameters.max_iterations,
            "manifest_sha256": summary["manifest_sha256"],
        },
        outputs=_path_outputs(
            {"manifest": output, "summary": resolved_summary}
        ),
    )


@task(name="check-split-manifest")
def check_split_manifest_task(params_path: str) -> dict[str, Any]:
    try:
        params = load_params(params_path)
        manifest = _require_path(params, "paths.manifest")
        rows = read_manifest(manifest)
    except (FileNotFoundError, ValueError, OSError) as exc:
        return _stage_error("check-split-manifest", exc)

    report = validate_manifest(rows)
    status = "ok" if report.is_valid else "failed"
    return _stage(
        "check-split-manifest",
        status,
        0 if status == "ok" else 1,
        (
            f"{report.images} images, {report.groups} groupe(s), "
            f"{len(report.errors)} erreur(s), "
            f"{len(report.warnings)} avertissement(s)."
        ),
        details={
            "images": report.images,
            "groups": report.groups,
            "errors": list(report.errors),
            "warnings": list(report.warnings),
        },
        outputs={"manifest": manifest.resolve().as_posix()},
    )


@task(name="audit-dataset")
def audit_dataset_task(params_path: str) -> dict[str, Any]:
    try:
        params = load_params(params_path)
        dataset = _require_path(params, "paths.dataset")
        manifest = _require_path(params, "paths.manifest")
        summary_path = params.path("paths.summary")
        output_dir = _require_path(params, "paths.audit_reports")
        result = audit_dataset(
            dataset,
            manifest,
            summary_path=summary_path,
            target_ratios=dict(params.value("audit.target_ratios")),
        )
        outputs = export_audit_reports(result, output_dir)
    except (
        FileNotFoundError,
        ValueError,
        DatasetAuditError,
        OSError,
    ) as exc:
        return _stage_error("audit-dataset", exc)

    errors = audit_errors(result)
    status = "ok" if result.is_valid else "failed"
    totals = result.stats["totals"]
    return _stage(
        "audit-dataset",
        status,
        0 if status == "ok" else 1,
        (
            f"{totals['images']} images, {totals['groups']} groupe(s), "
            f"{len(errors)} erreur(s) d'intégrité, "
            f"{len(result.warnings)} avertissement(s)."
        ),
        details={
            "images": totals["images"],
            "groups": totals["groups"],
            "errors": errors[:20],
            "warnings": list(result.warnings[:20]),
        },
        outputs=_path_outputs(outputs),
    )


@task(name="review-annotations")
def review_annotations_task(params_path: str) -> dict[str, Any]:
    try:
        params = load_params(params_path)
        dataset = _require_path(params, "paths.dataset")
        manifest = _require_path(params, "paths.manifest")
        corrections = _require_path(params, "paths.annotation_corrections")
        output_dir = _require_path(params, "paths.review_reports")
        thresholds = {
            key: float(params.value(f"anomaly_detector.{key}"))
            for key in DETECTOR_THRESHOLD_KEYS
        }
        result = build_annotation_review(
            dataset,
            manifest_path=manifest,
            corrections_path=corrections,
            ensure_correction_log=bool(
                params.value("review.create_correction_log")
            ),
            detector_thresholds=thresholds,
        )
        outputs = export_review_reports(result, output_dir)
    except (
        FileNotFoundError,
        ValueError,
        AnnotationReviewError,
        OSError,
    ) as exc:
        return _stage_error("review-annotations", exc)

    return _stage(
        "review-annotations",
        "ok",
        0,
        (
            f"{result.stats['images_scanned']} image(s) analysée(s), "
            f"{result.stats['total_items']} élément(s) en revue, "
            f"journal de correction : {result.correction_log_action}."
        ),
        details={
            "images_scanned": result.stats["images_scanned"],
            "total_items": result.stats["total_items"],
            "by_category": dict(result.stats["by_category"]),
            "by_priority": dict(result.stats["by_priority"]),
            "correction_log_action": result.correction_log_action,
            "corrections_path": result.corrections_path.resolve().as_posix(),
        },
        outputs=_path_outputs(outputs),
    )


@task(name="build-dataset")
def build_dataset_task(
    params_path: str,
    version_override: str | None = None,
    output_override: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    try:
        params = load_params(params_path)
        source = _require_path(params, "paths.dataset")
        manifest = _require_path(params, "paths.manifest")
        summary_path = params.path("paths.summary")
        processed_vision = params.path("paths.processed_vision")

        if version_override is not None:
            target = resolve_build_target(
                version=version_override,
                processed_vision=processed_vision,
            )
        elif output_override is not None:
            target = resolve_build_target(output=output_override)
        else:
            target = resolve_build_target(
                version=params.value("build_dataset.version"),
                output=params.path("build_dataset.output"),
                processed_vision=processed_vision,
            )

        result = build_dataset(
            source,
            manifest,
            target,
            summary_path=summary_path,
            dry_run=bool(dry_run),
        )
    except (
        FileNotFoundError,
        ValueError,
        GroupingError,
        DatasetBuildError,
        OSError,
    ) as exc:
        return _stage_error("build-dataset", exc)

    errors = build_errors(result)
    if not result.is_valid:
        status = "failed"
    elif result.dry_run or result.target_created:
        status = "ok"
    else:
        status = "failed"
    exit_code = 0 if status == "ok" else 1
    mode = "simulation" if result.dry_run else (
        "créé" if result.target_created else "non créé"
    )
    outputs = {"target": result.target_path.resolve().as_posix()}
    if result.target_created:
        outputs["data_yaml"] = result.data_yaml_path.resolve().as_posix()
        outputs["provenance"] = result.provenance_path.resolve().as_posix()
    return _stage(
        "build-dataset",
        status,
        exit_code,
        (
            f"{len(result.files)} fichier(s), cible {mode} : "
            f"{result.target_path}"
        ),
        details={
            "dry_run": result.dry_run,
            "target_created": result.target_created,
            "images": len(result.files),
            "errors": errors[:20],
            "warnings": list(result.warnings[:20]),
        },
        outputs=outputs,
    )


# ----------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------
ANALYSIS_STAGES: tuple[
    tuple[str, Callable[[str], dict[str, Any]]], ...
] = (
    ("validate-annotations", validate_annotations_task),
    ("detect-anomalies", detect_anomalies_task),
    ("build-grouping", build_grouping_task),
    ("build-split-manifest", build_split_manifest_task),
    ("check-split-manifest", check_split_manifest_task),
    ("audit-dataset", audit_dataset_task),
    ("review-annotations", review_annotations_task),
)


def _configured_build_requested(params: PipelineParams) -> bool:
    if params.value("build_dataset.version") is not None:
        return True
    return params.path("build_dataset.output") is not None


def run_vision_pipeline(
    params_path: str | Path | None = None,
    *,
    version: str | None = None,
    output: str | None = None,
    skip_build: bool = False,
    build_dry_run: bool = False,
) -> dict[str, Any]:
    """Exécute séquentiellement le pipeline et retourne un rapport sérialisable."""
    resolved = _resolve_params_path(params_path)
    params = load_params(resolved)
    resolved_text = str(params.source_path)

    stages: list[dict[str, Any]] = []
    failed_stage: str | None = None
    exit_code = 0

    for stage_name, stage_function in ANALYSIS_STAGES:
        result = _invoke_stage(stage_name, stage_function, resolved_text)
        stages.append(result)
        _log_stage(result)
        if result["status"] not in {"ok", "skipped"}:
            failed_stage = stage_name
            exit_code = int(result.get("exit_code", 1)) or 1
            break

    if failed_stage is None:
        if skip_build:
            build_requested = False
            skip_reason = "Construction ignorée explicitement (--skip-build)."
        elif version is not None or output is not None:
            build_requested = True
            skip_reason = ""
        elif _configured_build_requested(params):
            build_requested = True
            skip_reason = ""
        else:
            build_requested = False
            skip_reason = (
                "Aucune cible configurée (build_dataset.version/output) ; "
                "aucune nouvelle version créée."
            )

        if build_requested:
            result = _invoke_stage(
                "build-dataset",
                build_dataset_task,
                resolved_text,
                version_override=version,
                output_override=output,
                dry_run=bool(build_dry_run),
            )
        else:
            result = _stage("build-dataset", "skipped", 0, skip_reason)
        stages.append(result)
        _log_stage(result)
        if result["status"] not in {"ok", "skipped"}:
            failed_stage = "build-dataset"
            exit_code = int(result.get("exit_code", 1)) or 1

    return {
        "ok": failed_stage is None,
        "exit_code": exit_code,
        "orchestrator": "prefect" if PREFECT_AVAILABLE else "local",
        "params_file": params.source_path.as_posix(),
        "params_sha256": params.sha256,
        "stages": stages,
        "failed_stage": failed_stage,
        "stage_order": list(STAGE_ORDER),
    }


@flow(name="aerosense-vision-preprocessing")
def vision_preprocessing_flow(
    params_path: str | None = None,
    version: str | None = None,
    output: str | None = None,
    skip_build: bool = False,
    build_dry_run: bool = False,
) -> dict[str, Any]:
    """Flux Prefect principal du pipeline vision (préparation et audit)."""
    report = run_vision_pipeline(
        params_path,
        version=version,
        output=output,
        skip_build=skip_build,
        build_dry_run=build_dry_run,
    )
    if not report["ok"]:
        raise VisionPipelineError(report)
    return report


def format_pipeline_report(report: dict[str, Any]) -> str:
    """Rendu texte lisible du rapport de pipeline."""
    lines = [
        "=" * 68,
        "PIPELINE VISION - AEROSENSE ML",
        "=" * 68,
        f"Paramètres    : {report.get('params_file')}",
        f"SHA-256       : {report.get('params_sha256')}",
        f"Orchestrateur : {report.get('orchestrator')}",
        "",
        "Étapes :",
    ]
    for stage in report.get("stages", []):
        label = STATUS_LABELS.get(str(stage.get("status")), "?")
        lines.append(
            f"  [{label:6s}] {stage.get('stage', '?'):24s} : "
            f"{stage.get('summary', '')}"
        )
        details = stage.get("details") or {}
        messages = details.get("errors") or []
        if isinstance(messages, list):
            for message in messages[:10]:
                lines.append(f"      - {message}")
        outputs = stage.get("outputs") or {}
        for key in sorted(outputs):
            lines.append(f"      {key}: {outputs[key]}")
    failed = report.get("failed_stage")
    lines.append("")
    if report.get("ok"):
        lines.append("Statut global : OK")
    else:
        lines.append(f"Statut global : ECHEC (étape {failed})")
    return "\n".join(lines)


__all__ = [
    "PREFECT_AVAILABLE",
    "STAGE_ORDER",
    "VisionPipelineError",
    "build_dataset_task",
    "build_grouping_task",
    "build_split_manifest_task",
    "check_split_manifest_task",
    "detect_anomalies_task",
    "format_pipeline_report",
    "review_annotations_task",
    "run_vision_pipeline",
    "validate_annotations_task",
    "vision_preprocessing_flow",
]
