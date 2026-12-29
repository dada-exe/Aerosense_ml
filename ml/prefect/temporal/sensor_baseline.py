"""Baseline temporelle AE : classification début de vie / fin de vie.

Définition de la cible (proxy, sans label externe) :

- pour chaque run (condition, spécimen), les cycles enregistrés sont
  normalisés par le dernier cycle observé du run ;
- ``early_life`` : cycles normalisés <= ``early_fraction`` ;
- ``late_life`` : cycles normalisés >= 1 - ``late_fraction`` ;
- les fenêtres intermédiaires sont exclues.

Le split est fait par spécimen (toutes conditions confondues) pour éviter
qu'un même spécimen apparaisse dans plusieurs splits. La normalisation
(StandardScaler) et la régression logistique sont ajustées sur le train
uniquement.
"""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ml.prefect.mlflow_utils.tracker import (
    ExperimentError,
    experiment_exit_code,
    log_sensor_experiment,
)
from ml.prefect.vision.params import PipelineParams

from .sensor_data import (
    AERun,
    SensorDataError,
    ae_cache_dir,
    atomic_write_json,
    load_ae_runs,
    sha256_file,
    utc_now,
)

SPLIT_NAMES = ("train", "valid", "test")
BASELINE_SAFE_NAME = (
    lambda value: isinstance(value, str)
    and bool(value.strip())
    and "/" not in value
    and "\\" not in value
    and value.strip() not in {".", ".."}
)


class BaselineError(ValueError):
    """Erreur de configuration, de données ou d'évaluation de la baseline."""


@dataclass(frozen=True)
class PhaseDataset:
    X: np.ndarray
    y: np.ndarray
    specimen: np.ndarray
    condition: np.ndarray
    feature_names: tuple[str, ...]
    early_fraction: float
    late_fraction: float
    runs_total: int
    runs_used: int


def _require_imports():
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:  # pragma: no cover - dépend de l'environnement
        raise BaselineError(
            "scikit-learn est requis pour la baseline capteurs."
        ) from exc
    return (
        LogisticRegression,
        StandardScaler,
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )


def split_specimens(
    specimens: Sequence[int],
    ratios: Mapping[str, float],
    seed: int,
    *,
    split_names: Sequence[str] = SPLIT_NAMES,
) -> dict[str, list[int]]:
    """Répartit des spécimens uniques entre splits, de façon déterministe.

    Les Fenwick/plus forts restes sont utilisés pour convertir les ratios en
    nombres entiers ; chaque split doit recevoir au moins un spécimen.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise BaselineError("seed doit être un entier.")
    names = tuple(split_names)
    if set(ratios.keys()) != set(names):
        raise BaselineError(
            "ratios doit contenir exactement les splits : " + ", ".join(names)
        )
    cleaned: list[tuple[int, ...]] = []
    for item in specimens:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise BaselineError("Les identifiants de spécimen doivent être entiers.")
        cleaned.append((int(item),))
    unique = sorted({item[0] for item in cleaned})
    if len(unique) < len(names):
        raise BaselineError(
            f"Au moins {len(names)} spécimens sont nécessaires pour créer "
            "train/valid/test."
        )
    ratio_values: dict[str, float] = {}
    for name in names:
        raw = ratios[name]
        if isinstance(raw, bool) or not isinstance(raw, (int, float, np.floating)):
            raise BaselineError(f"Ratio invalide pour {name}.")
        value = float(raw)
        if not np.isfinite(value) or value <= 0:
            raise BaselineError(f"Ratio strictement positif requis pour {name}.")
        ratio_values[name] = value
    if abs(sum(ratio_values.values()) - 1.0) > 1e-6:
        raise BaselineError("La somme des ratios de split doit valoir 1.0.")

    total = len(unique)
    exact = {name: total * ratio_values[name] for name in names}
    counts = {name: int(np.floor(exact[name])) for name in names}
    remaining = total - sum(counts.values())
    order = sorted(
        range(len(names)),
        key=lambda index: (-(exact[names[index]] - counts[names[index]]), index),
    )
    for offset in range(remaining):
        counts[names[order[offset % len(order)]]] += 1
    empty = [name for name in names if counts[name] < 1]
    if empty:
        raise BaselineError(
            "Chaque split doit contenir au moins un spécimen (ratios trop "
            "déséquilibrés pour " + ", ".join(empty) + ")."
        )

    shuffled = np.random.default_rng(int(seed)).permutation(unique).tolist()
    result: dict[str, list[int]] = {}
    start = 0
    for name in names:
        stop = start + counts[name]
        result[name] = sorted(int(value) for value in shuffled[start:stop])
        start = stop
    all_assigned = [value for name in names for value in result[name]]
    if sorted(all_assigned) != unique:
        raise BaselineError("Répartition des spécimens incohérente.")
    return result


def build_phase_dataset(
    runs: Sequence[AERun],
    *,
    early_fraction: float,
    late_fraction: float,
) -> PhaseDataset:
    """Extrait les fenêtres début/fin de vie de chaque run."""
    if isinstance(early_fraction, bool) or not isinstance(
        early_fraction, (int, float, np.floating)
    ):
        raise BaselineError("early_fraction doit être un nombre.")
    if isinstance(late_fraction, bool) or not isinstance(
        late_fraction, (int, float, np.floating)
    ):
        raise BaselineError("late_fraction doit être un nombre.")
    early = float(early_fraction)
    late = float(late_fraction)
    if not (0 < early <= 0.5):
        raise BaselineError("early_fraction doit être dans ]0, 0.5].")
    if not (0 < late <= 0.5):
        raise BaselineError("late_fraction doit être dans ]0, 0.5].")
    if early + late >= 1.0:
        raise BaselineError("early_fraction + late_fraction doit être < 1.")
    if not runs:
        raise BaselineError("Aucun run AE fourni pour construire le dataset.")

    feature_names: tuple[str, ...] | None = None
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    specimen_parts: list[np.ndarray] = []
    condition_parts: list[np.ndarray] = []
    runs_used = 0
    for run in runs:
        if feature_names is None:
            feature_names = run.feature_names
        elif run.feature_names != feature_names:
            raise BaselineError(
                f"Noms de features incohérents pour {run.condition}."
            )
        cycles = np.asarray(run.time_cycle, dtype=np.float64)
        if cycles.ndim != 1 or cycles.size == 0 or not np.isfinite(cycles).all():
            raise BaselineError(
                f"Cycles invalides pour {run.condition}/sample_{run.specimen:02d}."
            )
        cycles_max = float(cycles.max())
        if cycles_max <= 0:
            raise BaselineError(
                f"Cycle maximal invalide pour {run.condition}/sample_{run.specimen:02d}."
            )
        normalized = cycles / cycles_max
        early_mask = normalized <= early + 1e-12
        late_mask = normalized >= (1.0 - late) - 1e-12
        overlap = early_mask & late_mask
        if overlap.any():
            late_mask = late_mask & ~overlap
        keep = early_mask | late_mask
        if not early_mask.any() or not late_mask.any():
            raise BaselineError(
                f"Run {run.condition}/sample_{run.specimen:02d} sans fenêtre "
                "début ou fin de vie."
            )
        x_parts.append(np.asarray(run.features[keep], dtype=np.float64))
        y_parts.append(late_mask[keep].astype(np.int64))
        specimen_parts.append(
            np.full(int(keep.sum()), int(run.specimen), dtype=np.int64)
        )
        condition_parts.append(
            np.full(int(keep.sum()), run.condition, dtype=object)
        )
        runs_used += 1
    assert feature_names is not None
    x = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    specimens = np.concatenate(specimen_parts, axis=0)
    conditions = np.concatenate(condition_parts, axis=0).astype(str)
    if x.ndim != 2 or len(y) != x.shape[0]:
        raise BaselineError("Dataset de phases incohérent.")
    if len(np.unique(y)) < 2:
        raise BaselineError(
            "Le dataset de phases doit contenir les classes début et fin de vie."
        )
    return PhaseDataset(
        X=x,
        y=y,
        specimen=specimens,
        condition=conditions,
        feature_names=tuple(feature_names),
        early_fraction=early,
        late_fraction=late,
        runs_total=len(runs),
        runs_used=runs_used,
    )


def binary_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray
) -> dict[str, Any]:
    (
        _,
        _,
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    ) = _require_imports()
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    classes = np.unique(y_true)
    accuracy = float(accuracy_score(y_true, y_pred)) if len(y_true) else None
    balanced = (
        float(balanced_accuracy_score(y_true, y_pred))
        if len(classes) >= 2
        else None
    )
    roc_auc = (
        float(roc_auc_score(y_true, y_score)) if len(classes) >= 2 else None
    )
    return {
        "n_samples": int(len(y_true)),
        "n_early": int((y_true == 0).sum()),
        "n_late": int((y_true == 1).sum()),
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "precision_late": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall_late": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_late": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
    }


def compute_phase_baseline(
    dataset: PhaseDataset,
    specimen_split: Mapping[str, Sequence[int]],
    *,
    max_iter: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ajuste la baseline sur train et évalue sur valid/test (par spécimen)."""
    if not isinstance(max_iter, (int, np.integer)) or isinstance(max_iter, bool):
        raise BaselineError("max_iter doit être un entier.")
    if int(max_iter) < 1:
        raise BaselineError("max_iter doit être >= 1.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise BaselineError("seed doit être un entier.")
    names = tuple(specimen_split.keys())
    if set(names) != set(SPLIT_NAMES):
        raise BaselineError("specimen_split doit contenir train, valid et test.")
    split_sets = {name: {int(v) for v in specimen_split[name]} for name in names}
    if len({frozenset(values) for values in split_sets.values()}) != len(names):
        raise BaselineError("Un spécimen apparaît dans plusieurs splits.")
    union = set().union(*split_sets.values())
    dataset_specimens = {int(v) for v in np.unique(dataset.specimen)}
    if union != dataset_specimens:
        raise BaselineError(
            "Le split par spécimen ne couvre pas exactement les spécimens du dataset."
        )
    for name in names:
        if not split_sets[name]:
            raise BaselineError(f"Split vide : {name}.")

    (
        LogisticRegression,
        StandardScaler,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
    ) = _require_imports()

    masks = {
        name: np.isin(dataset.specimen, list(split_sets[name])) for name in names
    }
    X = {name: dataset.X[masks[name]] for name in names}
    y = {name: dataset.y[masks[name]] for name in names}
    if len(np.unique(y["train"])) < 2:
        raise BaselineError("Le train doit contenir les deux classes.")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X["train"])
    classifier = LogisticRegression(
        max_iter=int(max_iter),
        class_weight="balanced",
        random_state=int(seed),
        solver="lbfgs",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        classifier.fit(X_train_scaled, y["train"])
    fit_warnings = [
        f"{type(item.message).__name__}: {item.message}" for item in caught
    ]
    model_artifacts = {
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coef": classifier.coef_.tolist(),
        "intercept": classifier.intercept_.tolist(),
        "classes": classifier.classes_.tolist(),
        "n_iter": [int(value) for value in np.atleast_1d(classifier.n_iter_)],
        "fit_warnings": fit_warnings,
    }

    majority_class = 1 if float(y["train"].mean()) > 0.5 else 0
    metrics: dict[str, Any] = {}
    for name in names:
        scaled = scaler.transform(X[name])
        predictions = classifier.predict(scaled).astype(np.int64)
        scores = classifier.predict_proba(scaled)[:, 1]
        split_metrics = binary_metrics(y[name], predictions, scores)
        split_metrics["majority_baseline_accuracy"] = float(
            (y[name] == majority_class).mean()
        )
        metrics[name] = split_metrics

    per_condition_test: dict[str, Any] = {}
    test_mask = masks["test"]
    test_x = dataset.X[test_mask]
    test_y = dataset.y[test_mask]
    test_conditions = dataset.condition[test_mask]
    for condition in sorted(set(test_conditions.tolist())):
        condition_mask = test_conditions == condition
        scaled = scaler.transform(test_x[condition_mask])
        predictions = classifier.predict(scaled).astype(np.int64)
        scores = classifier.predict_proba(scaled)[:, 1]
        per_condition_test[condition] = binary_metrics(
            test_y[condition_mask], predictions, scores
        )

    by_condition: dict[str, Any] = {}
    for condition in sorted(set(dataset.condition.tolist())):
        condition_mask = dataset.condition == condition
        by_condition[condition] = {
            "windows": int(condition_mask.sum()),
            "early": int(((dataset.y == 0) & condition_mask).sum()),
            "late": int(((dataset.y == 1) & condition_mask).sum()),
        }
    feature_names_sha = hashlib.sha256(
        "\n".join(dataset.feature_names).encode("utf-8")
    ).hexdigest()
    body = {
        "task": "phase_classification",
        "positive_class": "late_life",
        "negative_class": "early_life",
        "label_definition": {
            "normalization": "cycle / dernier cycle enregistre du run",
            "early_life": f"cycle_normalise <= {dataset.early_fraction}",
            "late_life": (
                f"cycle_normalise >= {1.0 - dataset.late_fraction:.12g}"
            ),
            "middle_excluded": True,
            "note": (
                "Proxy temporel derive des cycles enregistres ; aucun label "
                "externe de defaillance n'est disponible dans les fichiers."
            ),
        },
        "dataset": {
            "runs_total": dataset.runs_total,
            "runs_used": dataset.runs_used,
            "windows_selected": int(len(dataset.y)),
            "windows_early": int((dataset.y == 0).sum()),
            "windows_late": int((dataset.y == 1).sum()),
            "features": int(dataset.X.shape[1]),
            "feature_names_sha256": feature_names_sha,
            "specimens": sorted(int(v) for v in np.unique(dataset.specimen)),
            "conditions": sorted(
                set(str(v) for v in np.unique(dataset.condition).tolist())
            ),
            "by_condition": by_condition,
        },
        "split": {
            "by": "specimen",
            "specimens": {name: sorted(split_sets[name]) for name in names},
        },
        "model": {
            "type": "StandardScaler+LogisticRegression",
            "max_iter": int(max_iter),
            "class_weight": "balanced",
            "random_state": int(seed),
            "solver": "lbfgs",
            "scaler_fit_split": "train",
            "n_iter": model_artifacts["n_iter"],
            "fit_warnings": fit_warnings,
            "converged_without_warning": not fit_warnings,
        },
        "metrics": metrics,
        "per_condition_test": per_condition_test,
    }
    return body, model_artifacts


def _default_name(params: PipelineParams) -> str:
    raw = params.value("sensors.baseline.name")
    if not BASELINE_SAFE_NAME(raw):
        raise BaselineError("sensors.baseline.name invalide.")
    return str(raw).strip()


def _resolve_name(params: PipelineParams, name: str | None) -> str:
    chosen = _default_name(params) if name is None else str(name).strip()
    if not BASELINE_SAFE_NAME(chosen):
        raise BaselineError(
            "Nom de baseline invalide (pas de séparateur de chemin ni '..')."
        )
    return chosen


def _output_path(
    params: PipelineParams, name: str, output_path: str | Path | None
) -> Path:
    if output_path is not None:
        return Path(output_path).expanduser().resolve()
    reports_dir = params.path("sensors.reports_dir")
    if reports_dir is None:
        raise BaselineError("sensors.reports_dir est obligatoire.")
    return reports_dir / "baseline" / f"{name}.json"


def _ratios(params: PipelineParams) -> dict[str, float]:
    raw = params.value("sensors.split.ratios")
    return {key: float(raw[key]) for key in SPLIT_NAMES}


def plan_sensor_baseline(
    params: PipelineParams,
    *,
    name: str | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    chosen = _resolve_name(params, name)
    target = _output_path(params, chosen, output_path)
    processed_dir = params.path("sensors.processed_dir")
    if processed_dir is None:
        raise BaselineError("sensors.processed_dir est obligatoire.")
    tracking_dir = params.path("sensors.tracking_dir")
    if tracking_dir is None:
        raise BaselineError("sensors.tracking_dir est obligatoire.")
    early = float(params.value("sensors.baseline.early_fraction"))
    late = float(params.value("sensors.baseline.late_fraction"))
    max_iter = int(params.value("sensors.baseline.max_iter"))
    seed = int(params.value("sensors.split.seed"))
    ratios = _ratios(params)
    cache_manifest = ae_cache_dir(processed_dir) / "manifest.json"
    return {
        "name": chosen,
        "processed_dir": processed_dir,
        "cache_manifest": cache_manifest,
        "cache_ready": cache_manifest.is_file(),
        "output_path": target,
        "output_exists": target.exists(),
        "tracking_dir": tracking_dir,
        "mlflow_experiment": str(params.value("sensors.mlflow_experiment")),
        "mlflow_tracking_uri": params.value("sensors.mlflow_tracking_uri"),
        "ratios": ratios,
        "seed": seed,
        "early_fraction": early,
        "late_fraction": late,
        "max_iter": max_iter,
        "params_sha256": params.sha256,
    }


def _format_plan_lines(plan: dict[str, Any]) -> list[str]:
    lines = [
        "Baseline temporelle AE — classification debut/fin de vie",
        f"  Nom              : {plan['name']}",
        f"  Cache AE         : {plan['processed_dir']} "
        f"({'present' if plan['cache_ready'] else 'absent'})",
        f"  Rapport JSON     : {plan['output_path']}"
        + (" (existant)" if plan["output_exists"] else ""),
        f"  Tracking JSON    : {plan['tracking_dir']}",
        f"  MLflow           : {plan['mlflow_experiment']} "
        f"(URI={plan['mlflow_tracking_uri'] or 'non configuree'})",
        f"  Cible            : early <= {plan['early_fraction']} | "
        f"late >= {1.0 - plan['late_fraction']:.6g} (cycles normalises)",
        f"  Split            : par specimen, ratios train/valid/test = "
        f"{plan['ratios']['train']}/{plan['ratios']['valid']}/{plan['ratios']['test']}, "
        f"seed={plan['seed']}",
        "  Modele           : StandardScaler (fit train) + LogisticRegression",
        f"  max_iter         : {plan['max_iter']}",
    ]
    return lines


def format_baseline_plan(plan: dict[str, Any]) -> str:
    lines = ["=" * 68, "PLAN BASELINE CAPTEURS AE", "=" * 68]
    lines.extend(_format_plan_lines(plan))
    return "\n".join(lines)


def run_sensor_baseline(
    params: PipelineParams,
    *,
    execute: bool = False,
    name: str | None = None,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    tracking_dir: str | Path | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment: str | None = None,
    disable_mlflow: bool = False,
) -> dict[str, Any]:
    plan = plan_sensor_baseline(params, name=name, output_path=output_path)
    if not execute:
        return {"status": "plan", "plan": plan}
    if not plan["cache_ready"]:
        raise BaselineError(
            "Cache AE absent : exécutez d'abord `python main.py sensors prepare`."
        )
    if plan["output_exists"] and not overwrite:
        raise BaselineError(
            f"Rapport déjà existant : {plan['output_path']} "
            "(utilisez --overwrite pour le remplacer)."
        )
    processed_dir = plan["processed_dir"]
    try:
        runs = load_ae_runs(processed_dir)
    except SensorDataError as exc:
        raise BaselineError(str(exc)) from exc
    dataset = build_phase_dataset(
        runs,
        early_fraction=plan["early_fraction"],
        late_fraction=plan["late_fraction"],
    )
    specimens = sorted(int(value) for value in np.unique(dataset.specimen))
    specimen_split = split_specimens(specimens, plan["ratios"], plan["seed"])
    body, _ = compute_phase_baseline(
        dataset,
        specimen_split,
        max_iter=plan["max_iter"],
        seed=plan["seed"],
    )
    manifest_path = ae_cache_dir(processed_dir) / "manifest.json"
    report = {
        "schema_version": 1,
        "name": plan["name"],
        "generated_at": utc_now(),
        "params_sha256": params.sha256,
        "provenance": {
            "ae_cache_manifest": "ae_features/manifest.json",
            "ae_cache_manifest_sha256": sha256_file(manifest_path),
        },
        "config": {
            "early_fraction": plan["early_fraction"],
            "late_fraction": plan["late_fraction"],
            "ratios": plan["ratios"],
            "seed": plan["seed"],
            "max_iter": plan["max_iter"],
        },
        **body,
    }
    report_path = atomic_write_json(plan["output_path"], report)
    try:
        tracking = log_sensor_experiment(
            report_path,
            params_path=params.source_path,
            tracking_dir=tracking_dir,
            mlflow_tracking_uri=mlflow_tracking_uri,
            mlflow_experiment=mlflow_experiment,
            disable_mlflow=disable_mlflow,
        )
    except ExperimentError as exc:
        raise BaselineError(
            f"Rapport écrit mais suivi d'expérience impossible : {exc}"
        ) from exc
    return {
        "status": "executed",
        "plan": plan,
        "report": report,
        "report_path": report_path,
        "tracking": tracking,
        "exit_code": experiment_exit_code(tracking),
    }


def format_baseline_result(result: dict[str, Any]) -> str:
    status = result.get("status")
    if status == "plan":
        lines = ["=" * 68, "PLAN BASELINE CAPTEURS AE", "=" * 68]
        lines.extend(_format_plan_lines(result["plan"]))
        lines.append(
            "\nAucune execution : relancez avec --execute pour entrainer et "
            "evaluer la baseline."
        )
        return "\n".join(lines)
    report = result["report"]
    plan = result["plan"]
    lines = ["=" * 68, "BASELINE CAPTEURS AE — RESULTAT", "=" * 68]
    lines.extend(_format_plan_lines(plan))
    lines.append(f"  Rapport ecrit    : {result['report_path']}")
    dataset = report["dataset"]
    lines.append(
        f"  Dataset          : {dataset['runs_used']} runs | "
        f"{dataset['windows_selected']} fenetres "
        f"({dataset['windows_early']} debut, {dataset['windows_late']} fin) | "
        f"{dataset['features']} features"
    )
    lines.append(
        "  Specimens        : "
        + " | ".join(
            f"{split}={report['split']['specimens'][split]}"
            for split in SPLIT_NAMES
        )
    )
    for split in SPLIT_NAMES:
        metrics = report["metrics"][split]
        auc = metrics["roc_auc"]
        balanced = metrics["balanced_accuracy"]
        lines.append(
            f"  {split:<6} : n={metrics['n_samples']} | "
            f"acc={metrics['accuracy']:.4f} | "
            f"bal_acc={balanced if balanced is None else f'{balanced:.4f}'} | "
            f"F1_late={metrics['f1_late']:.4f} | "
            f"AUC={auc if auc is None else f'{auc:.4f}'} | "
            f"baseline_majoritaire={metrics['majority_baseline_accuracy']:.4f}"
        )
    lines.append("  Test par condition :")
    for condition, metrics in report.get("per_condition_test", {}).items():
        lines.append(
            f"    {condition:<14} n={metrics['n_samples']:>5} "
            f"acc={metrics['accuracy']:.4f} f1_late={metrics['f1_late']:.4f}"
        )
    tracking = result.get("tracking")
    if isinstance(tracking, dict):
        lines.append(f"  Tracking JSON    : {tracking.get('record_file')}")
        mlflow = tracking.get("mlflow") or {}
        detail = f"  MLflow           : {mlflow.get('status')}"
        if mlflow.get("run_id"):
            detail += f" (run_id={mlflow['run_id']})"
        if mlflow.get("error"):
            detail += f" — {mlflow['error']}"
        lines.append(detail)
    return "\n".join(lines)
