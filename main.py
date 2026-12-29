#!/usr/bin/env python
"""Point d'entrée unique AeroSense_ML.

Ce fichier centralise :

- le lancement de tous les scripts du dépôt (registre + sous-commandes) ;
- le lancement de tous les tests unitaires du dossier ``tests/`` ;
- les commandes du pipeline vision (validation, anomalies, groupes,
  manifeste de split, contrôle de fuite).

Exemples ::

    python main.py scripts list
    python main.py scripts run validate-annotations
    python main.py scripts run audit-yolo
    python main.py scripts run-all
    python main.py tests list
    python main.py tests run
    python main.py tests run grouping split_builder
    python main.py build-grouping
    python main.py build-split-manifest
    python main.py audit-dataset
    python main.py review-annotations
    python main.py build-dataset --version v3 --dry-run
    python main.py pipeline run
    python main.py pipeline run --version v3 --dry-run
    python main.py experiments log --run-dir runs/vision/yolo11n_baseline-2
    python main.py experiments list
    python main.py training plan
    python main.py training run --execute
    python main.py training run --resume --execute
    python main.py evaluation plan
    python main.py evaluation run --execute
    python main.py inference plan
    python main.py inference run --execute
    python main.py models deploy runs/vision/yolo11n_baseline-2/weights/best.pt
    python main.py models list
    python main.py models current
    python main.py models rollback --to v1
    python main.py metrics show
    python main.py params show
    python main.py params check
    python main.py labels
    python main.py labels --service mlflow
    python main.py scripts list --label audit
    python main.py --params params.yaml build-split-manifest

Chaque commande possède des labels descriptifs (données, entraînement,
Prefect, MLflow, etc.) et les services Docker Compose associés, consultables
avec ``python main.py labels``.

Les paramètres par défaut des commandes du pipeline sont lus dans
``params.yaml`` (racine du dépôt, surchargeable avec ``--params``). Les
options de ligne de commande ont toujours priorité sur ``params.yaml``.

Aucun script n'est modifié par ce lanceur. Les scripts marqués
``protected`` ou ``heavy`` sont ignorés par ``scripts run-all`` sauf option
explicite (``--include-protected`` / ``--include-heavy``) afin de ne jamais
écraser un dataset historique ni lancer un entraînement par accident.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
import unittest
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.prefect.vision.params import (  # noqa: E402
    ParamsError,
    PipelineParams,
    format_params,
    load_params,
)
from ml.prefect.mlflow_utils.task_metrics import (  # noqa: E402
    FILENAME as TASK_METRICS_FILENAME,
    TaskMetricsError,
    record_task_run,
)

DEFAULT_PARAMS = ROOT / "params.yaml"
DETECTOR_THRESHOLD_KEYS = (
    "min_area_ratio",
    "min_side_px",
    "max_aspect_ratio",
    "overlap_threshold",
    "duplicate_threshold",
)
WORKSPACE = ROOT / "aerosence_workspace"
DEFAULT_PROCESSED_VISION = ROOT / "data" / "processed" / "vision"
DEFAULT_DATASET = (
    DEFAULT_PROCESSED_VISION / "aircraft_damage_detection_v2"
)
DEFAULT_METADATA = ROOT / "data" / "metadata" / "vision"
DEFAULT_PHYSICAL_GROUPS = DEFAULT_METADATA / "physical_groups.csv"
DEFAULT_GROUPING_DECISIONS = DEFAULT_METADATA / "grouping_decisions.csv"
DEFAULT_NEAR_DUPLICATES = (
    WORKSPACE / "aircraft_image_audit" / "perceptual_duplicates.csv"
)
DEFAULT_MANIFEST = DEFAULT_METADATA / "split_manifest.csv"
DEFAULT_CORRECTIONS_LOG = DEFAULT_METADATA / "annotation_corrections.csv"
DEFAULT_GROUPING_REPORTS = ROOT / "runs" / "vision" / "grouping_audit"
DEFAULT_AUDIT_REPORTS = ROOT / "runs" / "vision" / "dataset_audit"
DEFAULT_REVIEW_REPORTS = ROOT / "runs" / "vision" / "annotation_review"
DEFAULT_ANOMALY_CSV = (
    ROOT / "runs" / "vision" / "anomaly_audit" / "annotation_anomalies.csv"
)


@dataclass(frozen=True)
class ScriptSpec:
    name: str
    description: str
    category: str
    path: str | None = None
    builtin: str | None = None
    cwd: str | None = None
    heavy: bool = False
    protected: bool = False
    labels: tuple[str, ...] = ()
    services: tuple[str, ...] = ("local",)


@dataclass(frozen=True)
class CommandLabel:
    """Label descriptif d'une commande ``main.py`` et service(s) concerné(s)."""

    command: str
    labels: tuple[str, ...]
    purpose: str
    services: tuple[str, ...] = ("local",)


def _ws(filename: str) -> str:
    return f"aerosence_workspace/{filename}"


def _ws_script(filename: str) -> str:
    return f"aerosence_workspace/scripts/{filename}"


_RAW_SCRIPTS: tuple[ScriptSpec, ...] = (
    # ------------------------------------------------------------------
    # Pipeline vision intégré (modules ml/prefect/vision)
    # ------------------------------------------------------------------
    ScriptSpec(
        name="validate-annotations",
        description=(
            "Valide le format des annotations YOLO du dataset préparé (v2 par défaut)"
        ),
        category="pipeline",
        builtin="validate-annotations",
    ),
    ScriptSpec(
        name="detect-anomalies",
        description=(
            "Détecte les anomalies géométriques et exporte le CSV d'audit"
        ),
        category="pipeline",
        builtin="detect-anomalies",
    ),
    ScriptSpec(
        name="build-grouping",
        description=(
            "Construit les groupes physiques + quasi-doublons et écrit les "
            "rapports de conflits/revue"
        ),
        category="pipeline",
        builtin="build-grouping",
    ),
    ScriptSpec(
        name="build-split-manifest",
        description=(
            "Construit le manifeste de split déterministe sans fuite de groupe"
        ),
        category="pipeline",
        builtin="build-split-manifest",
    ),
    ScriptSpec(
        name="check-split-manifest",
        description="Vérifie qu'un manifeste de split ne contient aucune fuite",
        category="pipeline",
        builtin="check-split-manifest",
    ),
    ScriptSpec(
        name="audit-dataset",
        description=(
            "Audite le manifeste, les distributions et les transitions "
            "source -> split candidat"
        ),
        category="pipeline",
        builtin="audit-dataset",
    ),
    ScriptSpec(
        name="review-annotations",
        description=(
            "Construit la file de revue (structurel, géométrique, sémantique) et "
            "le journal de correction"
        ),
        category="pipeline",
        builtin="review-annotations",
    ),
    ScriptSpec(
        name="build-dataset",
        description=(
            "Matérialise un manifeste validé dans une nouvelle version de "
            "dataset (simulation avec --dry-run, n'écrase jamais l'existant)"
        ),
        category="pipeline",
        builtin="build-dataset",
    ),
    # ------------------------------------------------------------------
    # Scripts historiques à la racine
    # ------------------------------------------------------------------
    ScriptSpec(
        name="audit-yolo",
        description="Audit rapide du dataset YOLO brut (images, labels, classes)",
        category="audit-raw",
        path="audit_yolo.py",
    ),
    ScriptSpec(
        name="inspect-yolo-formats",
        description="Répartition des formats d'annotations du dataset brut",
        category="audit-raw",
        path="inspect_yolo_formats.py",
    ),
    ScriptSpec(
        name="validate-yolo-annotations",
        description="Valide les annotations du dataset brut (bbox/polygones)",
        category="audit-raw",
        path="validate_yolo_annotations.py",
    ),
    ScriptSpec(
        name="legacy-test-annotation-validator",
        description=(
            "Ancien lanceur ad hoc de validation v2 (préférer validate-annotations "
            "et les tests unitaires)"
        ),
        category="tests-legacy",
        path="test_annotation_validator.py",
    ),
    ScriptSpec(
        name="legacy-test-anomaly-detector",
        description=(
            "Ancien lanceur ad hoc d'anomalies v2 (préférer detect-anomalies "
            "et les tests unitaires)"
        ),
        category="tests-legacy",
        path="test_anomaly_detector.py",
    ),
    ScriptSpec(
        name="train-yolo",
        description="Entraînement baseline YOLO11n (long, GPU, écrit dans runs/)",
        category="training",
        path="ml/prefect/vision/train_yolo.py",
        heavy=True,
        protected=True,
    ),
    # ------------------------------------------------------------------
    # Scripts historiques aerosence_workspace/
    # ------------------------------------------------------------------
    ScriptSpec(
        name="prepare-aircraft-yolo",
        description="Reconvertit le dataset brut vers aircraft_damage_detection",
        category="dataset-legacy",
        path=_ws("prepare_aircraft_yolo.py"),
        cwd="aerosence_workspace",
        protected=True,
    ),
    ScriptSpec(
        name="build-yolo-dataset",
        description="Reconstruit aircraft_damage_detection_v2 depuis le manifeste legacy",
        category="dataset-legacy",
        path=_ws("build_yolo_dataset.py"),
        cwd="aerosence_workspace",
        protected=True,
    ),
    ScriptSpec(
        name="prepare-grouped-split",
        description="Ancien regroupement heuristique + pHash (sans groupes physiques)",
        category="grouping-legacy",
        path=_ws("prepare_grouped_split.py"),
        cwd="aerosence_workspace",
        protected=True,
    ),
    ScriptSpec(
        name="optimize-grouped-split",
        description="Ancienne optimisation aléatoire de la répartition par groupes",
        category="grouping-legacy",
        path=_ws("optimize_grouped_split.py"),
        cwd="aerosence_workspace",
        protected=True,
    ),
    ScriptSpec(
        name="audit-perceptual-duplicates",
        description="Calcule les quasi-doublons pHash (comparaison de toutes les paires)",
        category="audit-vision",
        path=_ws("audit_perceptual_duplicates.py"),
        cwd="aerosence_workspace",
        heavy=True,
    ),
    ScriptSpec(
        name="audit-aircraft-images",
        description="Audit des images et labels du dataset préparé",
        category="audit-vision",
        path=_ws("audit_aircraft_images.py"),
        cwd="aerosence_workspace",
    ),
    ScriptSpec(
        name="audit-repeated-aircraft-images",
        description="Audit des images répétées / proches",
        category="audit-vision",
        path=_ws("audit_repeated_aircraft_images.py"),
        cwd="aerosence_workspace",
        heavy=True,
    ),
    ScriptSpec(
        name="audit-aircraft-group-classes",
        description="Distribution des classes par groupe d'images",
        category="audit-vision",
        path=_ws("audit_aircraft_group_classes.py"),
        cwd="aerosence_workspace",
    ),
    ScriptSpec(
        name="analyze-aircraft-filename-groups",
        description="Analyse les groupes déduits des noms de fichiers",
        category="audit-vision",
        path=_ws("analyze_aircraft_filename_groups.py"),
        cwd="aerosence_workspace",
    ),
    ScriptSpec(
        name="find-exact-duplicates",
        description="Recherche les doublons binaires exacts",
        category="audit-vision",
        path=_ws("find_exact_duplicates.py"),
        cwd="aerosence_workspace",
    ),
    ScriptSpec(
        name="generate-cross-split-sheets",
        description="Génère les planches de comparaison entre splits",
        category="audit-vision",
        path=_ws("generate_cross_split_sheets.py"),
        cwd="aerosence_workspace",
    ),
    ScriptSpec(
        name="inspect-aircraft-groups",
        description="Génère des aperçus des groupes d'images",
        category="audit-vision",
        path=_ws("inspect_aircraft_groups.py"),
        cwd="aerosence_workspace",
    ),
    ScriptSpec(
        name="inspect-aircraft-source-groups",
        description="Inspecte les groupes source (noms de fichiers)",
        category="audit-vision",
        path=_ws("inspect_aircraft_source_groups.py"),
        cwd="aerosence_workspace",
    ),
    ScriptSpec(
        name="inspect-similar-pair-labels",
        description="Compare les labels d'une paire d'images similaires",
        category="audit-vision",
        path=_ws("inspect_similar_pair_labels.py"),
        cwd="aerosence_workspace",
    ),
    ScriptSpec(
        name="inspect-unmatched-aircraft-names",
        description="Liste les noms d'images non reconnus par l'heuristique",
        category="audit-vision",
        path=_ws("inspect_unmatched_aircraft_names.py"),
        cwd="aerosence_workspace",
    ),
    ScriptSpec(
        name="preview-cross-split-pairs",
        description="Aperçus des paires d'images entre splits",
        category="audit-vision",
        path=_ws("preview_cross_split_pairs.py"),
        cwd="aerosence_workspace",
    ),
    ScriptSpec(
        name="preview-suspicious-aircraft-pairs",
        description="Aperçus des paires suspectes",
        category="audit-vision",
        path=_ws("preview_suspicious_aircraft_pairs.py"),
        cwd="aerosence_workspace",
    ),
    ScriptSpec(
        name="summarize-perceptual-duplicates",
        description="Résumé des quasi-doublons pHash",
        category="audit-vision",
        path=_ws("summarize_perceptual_duplicates.py"),
        cwd="aerosence_workspace",
    ),
    ScriptSpec(
        name="verify-cross-split-duplicates",
        description="Vérification des doublons entre splits",
        category="audit-vision",
        path=_ws("verify_cross_split_duplicates.py"),
        cwd="aerosence_workspace",
        heavy=True,
    ),
    ScriptSpec(
        name="visualize-aircraft-yolo",
        description="Génère des aperçus annotés du dataset",
        category="visualization",
        path=_ws("visualize_aircraft_yolo.py"),
        cwd="aerosence_workspace",
    ),
    # ------------------------------------------------------------------
    # Scripts ciblés aerosence_workspace/scripts/
    # ------------------------------------------------------------------
    ScriptSpec(
        name="analyze-annotation-overlaps",
        description="Analyse les chevauchements d'annotations d'une image",
        category="audit-annotations",
        path=_ws_script("analyze_annotation_overlaps.py"),
    ),
    ScriptSpec(
        name="compare-img-2911-annotations",
        description="Compare les annotations des trois variantes IMG_2911",
        category="audit-annotations",
        path=_ws_script("compare_img_2911_annotations.py"),
    ),
    ScriptSpec(
        name="inspect-suspicious-annotations",
        description="Inspecte visuellement les annotations suspectes",
        category="audit-annotations",
        path=_ws_script("inspect_suspicious_annotations.py"),
    ),
    ScriptSpec(
        name="compare-img-2911-variants",
        description="Comparaison visuelle (pHash/SSIM) des variantes IMG_2911",
        category="audit-registration",
        path=_ws_script("compare_img_2911_variants.py"),
    ),
    ScriptSpec(
        name="register-img-2911-sift",
        description="Recalage SIFT des variantes IMG_2911",
        category="audit-registration",
        path=_ws_script("register_img_2911_sift.py"),
    ),
    ScriptSpec(
        name="register-img-2911-variants",
        description="Recalage ORB des variantes IMG_2911",
        category="audit-registration",
        path=_ws_script("register_img_2911_variants.py"),
    ),
)

# Labels par script : indiquent à quoi sert la commande et dans quel contexte
# elle s'exécute (local, Prefect, MLflow, etc.).
SCRIPT_LABELS: dict[str, tuple[str, ...]] = {
    # Pipeline vision intégré
    "validate-annotations": ("donnees", "validation", "pipeline", "local"),
    "detect-anomalies": ("donnees", "anomalies", "pipeline", "local"),
    "build-grouping": ("donnees", "groupes", "pipeline", "local"),
    "build-split-manifest": ("donnees", "split", "manifeste", "pipeline", "local"),
    "check-split-manifest": ("donnees", "split", "validation", "pipeline", "local"),
    "audit-dataset": ("donnees", "audit", "pipeline", "local"),
    "review-annotations": ("donnees", "revue", "annotations", "pipeline", "local"),
    "build-dataset": ("donnees", "dataset", "pipeline", "local"),
    # Scripts historiques racine
    "audit-yolo": ("donnees", "audit", "brut", "local"),
    "inspect-yolo-formats": ("donnees", "audit", "formats", "brut", "local"),
    "validate-yolo-annotations": ("donnees", "validation", "brut", "local"),
    "legacy-test-annotation-validator": ("tests", "legacy", "validation", "local"),
    "legacy-test-anomaly-detector": ("tests", "legacy", "anomalies", "local"),
    "train-yolo": ("entrainement", "legacy", "lourd", "protege", "local"),
    # Scripts historiques aerosence_workspace/
    "prepare-aircraft-yolo": ("donnees", "dataset", "legacy", "protege", "local"),
    "build-yolo-dataset": ("donnees", "dataset", "legacy", "protege", "local"),
    "prepare-grouped-split": (
        "donnees", "groupes", "split", "legacy", "protege", "local"
    ),
    "optimize-grouped-split": (
        "donnees", "groupes", "split", "legacy", "protege", "local"
    ),
    "audit-perceptual-duplicates": (
        "donnees", "audit", "doublons", "lourd", "local"
    ),
    "audit-aircraft-images": ("donnees", "audit", "images", "local"),
    "audit-repeated-aircraft-images": (
        "donnees", "audit", "doublons", "lourd", "local"
    ),
    "audit-aircraft-group-classes": (
        "donnees", "audit", "groupes", "classes", "local"
    ),
    "analyze-aircraft-filename-groups": (
        "donnees", "audit", "groupes", "local"
    ),
    "find-exact-duplicates": ("donnees", "audit", "doublons", "local"),
    "generate-cross-split-sheets": (
        "donnees", "audit", "split", "visualisation", "local"
    ),
    "inspect-aircraft-groups": (
        "donnees", "audit", "groupes", "visualisation", "local"
    ),
    "inspect-aircraft-source-groups": ("donnees", "audit", "groupes", "local"),
    "inspect-similar-pair-labels": ("donnees", "audit", "annotations", "local"),
    "inspect-unmatched-aircraft-names": (
        "donnees", "audit", "groupes", "local"
    ),
    "preview-cross-split-pairs": (
        "donnees", "audit", "split", "visualisation", "local"
    ),
    "preview-suspicious-aircraft-pairs": (
        "donnees", "audit", "visualisation", "local"
    ),
    "summarize-perceptual-duplicates": ("donnees", "audit", "doublons", "local"),
    "verify-cross-split-duplicates": (
        "donnees", "audit", "split", "doublons", "lourd", "local"
    ),
    "visualize-aircraft-yolo": ("donnees", "visualisation", "local"),
    # Scripts ciblés aerosence_workspace/scripts/
    "analyze-annotation-overlaps": ("donnees", "annotations", "audit", "local"),
    "compare-img-2911-annotations": (
        "donnees", "annotations", "audit", "local"
    ),
    "inspect-suspicious-annotations": (
        "donnees", "annotations", "audit", "visualisation", "local"
    ),
    "compare-img-2911-variants": (
        "donnees", "annotations", "audit", "visualisation", "local"
    ),
    "register-img-2911-sift": (
        "donnees", "annotations", "audit", "recalage", "local"
    ),
    "register-img-2911-variants": (
        "donnees", "annotations", "audit", "recalage", "local"
    ),
}

_missing_labels = sorted(
    spec.name for spec in _RAW_SCRIPTS if not SCRIPT_LABELS.get(spec.name)
)
if _missing_labels:
    raise RuntimeError(
        f"Scripts sans labels dans main.py : {', '.join(_missing_labels)}"
    )

SCRIPTS: tuple[ScriptSpec, ...] = tuple(
    replace(spec, labels=SCRIPT_LABELS[spec.name]) for spec in _RAW_SCRIPTS
)
SCRIPTS_BY_NAME = {spec.name: spec for spec in SCRIPTS}
if len(SCRIPTS_BY_NAME) != len(SCRIPTS):
    raise RuntimeError("Noms de scripts dupliqués dans le registre main.py")

TOP_LEVEL_COMMAND_LABELS: tuple[CommandLabel, ...] = (
    CommandLabel(
        "labels",
        ("labels", "catalogue", "local"),
        "Lister les labels, rôles et services des commandes main.py",
    ),
    CommandLabel(
        "scripts list",
        ("scripts", "catalogue", "local"),
        "Lister les scripts enregistrés, leurs catégories, drapeaux et labels",
    ),
    CommandLabel(
        "scripts run",
        ("scripts", "execution", "local"),
        "Exécuter un script précis du registre avec ses arguments",
    ),
    CommandLabel(
        "scripts run-all",
        ("scripts", "execution", "lot", "local"),
        "Exécuter en lot les scripts sélectionnés (hors heavy/protected)",
    ),
    CommandLabel(
        "tests list",
        ("tests", "catalogue", "local"),
        "Lister les modules de tests unitaires disponibles",
    ),
    CommandLabel(
        "tests run",
        ("tests", "validation", "local"),
        "Exécuter tous les tests ou les modules nommés",
    ),
    CommandLabel(
        "tests run-all",
        ("tests", "validation", "local"),
        "Exécuter toute la suite de tests unitaires",
    ),
    CommandLabel(
        "pipeline run",
        ("pipeline", "donnees", "preparation", "prefect", "local"),
        "Enchaîner validation, groupes, manifeste, audit et revue ; "
        "matérialiser le dataset seulement si une cible est fournie",
        ("local", "prefect-server", "prefect-worker"),
    ),
    CommandLabel(
        "experiments log",
        ("experiences", "mlflow", "suivi", "local"),
        "Enregistrer un run Ultralytics en JSON local et dans MLflow si configuré",
        ("local", "mlflow"),
    ),
    CommandLabel(
        "experiments list",
        ("experiences", "suivi", "local"),
        "Lister les expériences enregistrées localement",
    ),
    CommandLabel(
        "training plan",
        ("entrainement", "plan", "local"),
        "Valider la configuration et afficher le plan YOLO sans entraîner",
    ),
    CommandLabel(
        "training run",
        ("entrainement", "execution", "prefect", "mlflow", "local"),
        "Planifier puis entraîner YOLO avec --execute et journaliser l'expérience",
        ("local", "prefect-server", "prefect-worker", "mlflow"),
    ),
    CommandLabel(
        "evaluation plan",
        ("evaluation", "plan", "local"),
        "Valider le modèle, le split gelé et afficher le plan d'évaluation YOLO",
    ),
    CommandLabel(
        "evaluation run",
        ("evaluation", "execution", "local"),
        "Planifier puis évaluer YOLO sur le split gelé avec --execute",
    ),
    CommandLabel(
        "inference plan",
        ("inference", "plan", "local"),
        "Valider le modèle, la source et afficher le plan d'inférence YOLO",
    ),
    CommandLabel(
        "inference run",
        ("inference", "execution", "local"),
        "Planifier puis produire les prédictions YOLO avec --execute",
    ),
    CommandLabel(
        "models list",
        ("modeles", "deploiement", "mlops", "local"),
        "Lister les versions de modèle déployées, la version active et l'historique",
    ),
    CommandLabel(
        "models current",
        ("modeles", "deploiement", "mlops", "local"),
        "Afficher la version de modèle actuellement active dans le registre",
    ),
    CommandLabel(
        "models deploy",
        ("modeles", "deploiement", "mlops", "local"),
        "Copier les poids dans le registre local et activer une nouvelle version",
        ("local", "backend"),
    ),
    CommandLabel(
        "models rollback",
        ("modeles", "deploiement", "rollback", "mlops", "local"),
        "Réactiver une version précédente du modèle sans supprimer les autres",
        ("local", "backend"),
    ),
    CommandLabel(
        "metrics show",
        ("metriques", "observabilite", "monitoring", "local"),
        "Afficher le résumé des durées, statuts et taux d'échec des tâches locales",
    ),
    CommandLabel(
        "deployments register",
        (
            "deploiements",
            "orchestration",
            "prefect",
            "docker",
            "local",
        ),
        "Enregistrer ou mettre à jour les déploiements Prefect des flux vision",
        ("prefect-server", "prefect-worker"),
    ),
    CommandLabel(
        "params show",
        ("configuration", "local"),
        "Afficher les paramètres effectifs résolus depuis params.yaml",
    ),
    CommandLabel(
        "params check",
        ("configuration", "validation", "local"),
        "Valider params.yaml et afficher son SHA-256",
    ),
    CommandLabel(
        "sensors prepare",
        ("capteurs", "donnees", "preparation", "local"),
        "Convertir les tables AE Features en cache standardisé via MATLAB",
    ),
    CommandLabel(
        "sensors explore",
        ("capteurs", "exploration", "donnees", "validation", "local"),
        "Inventorier les sources capteurs et valider le cache AE et le SHM",
    ),
    CommandLabel(
        "sensors baseline plan",
        ("capteurs", "baseline", "plan", "local"),
        "Afficher le plan de la baseline temporelle AE sans entraîner",
    ),
    CommandLabel(
        "sensors baseline run",
        ("capteurs", "baseline", "entrainement", "execution", "local"),
        "Entraîner et évaluer la baseline AE avec --execute",
    ),
    CommandLabel(
        "sensors sequence plan",
        ("capteurs", "sequence", "plan", "local"),
        "Afficher le plan d'un modèle séquentiel AE (CNN 1D ou GRU) sans entraîner",
    ),
    CommandLabel(
        "sensors sequence run",
        ("capteurs", "sequence", "entrainement", "execution", "local"),
        "Entraîner et évaluer un modèle séquentiel AE avec --execute",
    ),
)


def _build_command_labels() -> tuple[CommandLabel, ...]:
    entries = list(TOP_LEVEL_COMMAND_LABELS)
    entries.extend(
        CommandLabel(
            spec.builtin,
            spec.labels,
            spec.description,
            spec.services,
        )
        for spec in SCRIPTS
        if spec.builtin is not None
    )
    return tuple(entries)


COMMAND_LABELS: tuple[CommandLabel, ...] = _build_command_labels()
COMMAND_LABELS_BY_COMMAND = {
    entry.command: entry for entry in COMMAND_LABELS
}
if len(COMMAND_LABELS_BY_COMMAND) != len(COMMAND_LABELS):
    raise RuntimeError("Commandes dupliquées dans le catalogue de labels main.py")


# ----------------------------------------------------------------------
# Helpers chemins
# ----------------------------------------------------------------------
def _resolve_dataset(value: str | None) -> Path:
    return Path(value).expanduser() if value else DEFAULT_DATASET


def _resolve_optional_path(value: str | None) -> Path | None:
    if value is None:
        return None
    value = str(value).strip()
    if not value or value.lower() in {"none", "null", "-"}:
        return None
    return Path(value).expanduser()


def _namespace_params(args: argparse.Namespace) -> PipelineParams:
    params = getattr(args, "_params", None)
    if params is None:
        params = load_params(DEFAULT_PARAMS)
        args._params = params
    return params


def _path_default(params: PipelineParams, key: str) -> str:
    resolved = params.path(key)
    return str(resolved) if resolved is not None else ""


def _detector_thresholds(params: PipelineParams) -> dict[str, float]:
    return {
        key: float(params.value(f"anomaly_detector.{key}"))
        for key in DETECTOR_THRESHOLD_KEYS
    }


# ----------------------------------------------------------------------
# Commandes du pipeline vision
# ----------------------------------------------------------------------
def cmd_validate_annotations(args: argparse.Namespace) -> int:
    from ml.prefect.vision.annotation_validator import (
        AnnotationValidator,
        print_report,
    )

    dataset = _resolve_dataset(args.dataset)
    if not dataset.is_dir():
        print(f"ERREUR : dataset introuvable : {dataset}")
        return 2

    validator = AnnotationValidator(dataset)
    try:
        reports = validator.validate_dataset()
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERREUR : {exc}")
        return 2

    for report in reports:
        print_report(report)

    errors = sum(
        1
        for report in reports
        for issue in report.issues
        if issue.severity == "error"
    )
    total_images = sum(report.images for report in reports)
    total_annotations = sum(report.annotations for report in reports)
    print(
        f"\nTOTAL : {total_images} images, {total_annotations} annotations, "
        f"{errors} erreur(s) structurelle(s)."
    )
    print("Validation structurelle :", "OK" if errors == 0 else "ECHEC")
    return 0 if errors == 0 else 1


def cmd_detect_anomalies(args: argparse.Namespace) -> int:
    from ml.prefect.vision.anomaly_detector import AnnotationAnomalyDetector

    dataset = _resolve_dataset(args.dataset)
    if not dataset.is_dir():
        print(f"ERREUR : dataset introuvable : {dataset}")
        return 2

    params = _namespace_params(args)
    output = (
        Path(args.output).expanduser() if args.output else DEFAULT_ANOMALY_CSV
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    detector = AnnotationAnomalyDetector(
        dataset, **_detector_thresholds(params)
    )
    try:
        anomalies = detector.analyze_dataset()
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    detector.export_csv(output)

    print("\n========== DETECTION D'ANOMALIES GEOMETRIQUES ==========")
    print(f"Anomalies détectées : {len(anomalies)}")
    print("\nRépartition par type :")
    for name, count in sorted(
        Counter(a.anomaly_type for a in anomalies).items()
    ):
        print(f"{name:25s}: {count}")
    print("\nRépartition par split :")
    for name, count in sorted(Counter(a.split for a in anomalies).items()):
        print(f"{name:10s}: {count}")
    print(f"\nRapport CSV : {output.resolve()}")
    return 0


def _grouping_from_args(args: argparse.Namespace):
    from ml.prefect.vision.grouping import build_grouping

    return build_grouping(
        dataset_path=_resolve_dataset(args.dataset),
        near_duplicates_csv=_resolve_optional_path(args.near_duplicates),
        physical_groups_csv=_resolve_optional_path(args.physical_groups),
        grouping_decisions_csv=_resolve_optional_path(args.grouping_decisions),
        near_duplicate_max_distance=args.near_duplicate_max_distance,
        use_filename_heuristic=bool(
            getattr(args, "filename_heuristic", True)
        ),
    )


def cmd_build_grouping(args: argparse.Namespace) -> int:
    from ml.prefect.vision.grouping import (
        GroupingError,
        export_grouping_reports,
        summarize_grouping,
    )

    try:
        result = _grouping_from_args(args)
    except (FileNotFoundError, ValueError, GroupingError) as exc:
        print(f"ERREUR : {exc}")
        return 2

    output_dir = (
        Path(args.output_dir).expanduser()
        if args.output_dir
        else DEFAULT_GROUPING_REPORTS
    )
    paths = export_grouping_reports(result, output_dir)
    print(summarize_grouping(result))
    print("\nRapports générés :")
    for label, path in paths.items():
        print(f"  {label:10s}: {path.resolve()}")
    return 1 if result.error_conflicts else 0


def cmd_build_split_manifest(args: argparse.Namespace) -> int:
    from ml.prefect.vision.grouping import GroupingError, summarize_grouping
    from ml.prefect.vision.split_builder import (
        GroupingMetadataError,
        SplitError,
        SplitParameters,
        build_split_manifest,
        export_split_manifest,
        format_split_report,
    )

    params = _namespace_params(args)
    try:
        grouping = _grouping_from_args(args)
    except (FileNotFoundError, ValueError, GroupingError) as exc:
        print(f"ERREUR : {exc}")
        return 2

    try:
        parameters = SplitParameters(
            ratios=dict(params.value("split.ratios")),
            seed=args.seed,
            restarts=args.restarts,
            max_iterations=args.max_iterations,
        )
        build = build_split_manifest(grouping, parameters)
    except GroupingMetadataError as exc:
        print(f"ERREUR : {exc}")
        print(summarize_grouping(grouping))
        return 1
    except (SplitError, ValueError) as exc:
        print(f"ERREUR : {exc}")
        return 1

    output = Path(args.output).expanduser() if args.output else DEFAULT_MANIFEST
    summary_path = (
        Path(args.summary).expanduser() if args.summary else None
    )
    summary = export_split_manifest(build, output, summary_path)
    print(format_split_report(build))

    if grouping.source_leaks:
        print(
            f"\nNote : le dataset source contient {len(grouping.source_leaks)} "
            "groupe(s) déjà à cheval sur plusieurs splits ; ils sont réunis "
            "dans un seul split du nouveau manifeste."
        )
    print(f"\nManifeste : {output.resolve()}")
    print(f"Résumé    : {(summary_path or output.with_name(output.stem + '_summary.json')).resolve()}")
    print(f"SHA-256   : {summary['manifest_sha256']}")
    return 0


def cmd_check_split_manifest(args: argparse.Namespace) -> int:
    from ml.prefect.vision.split_builder import (
        read_manifest,
        validate_manifest,
    )

    path = Path(args.manifest).expanduser() if args.manifest else DEFAULT_MANIFEST
    try:
        rows = read_manifest(path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERREUR : {exc}")
        return 2

    report = validate_manifest(rows)
    print(f"Manifeste : {path.resolve()}")
    print(f"Images    : {report.images}")
    print(f"Groupes   : {report.groups}")
    print(f"Erreurs   : {len(report.errors)}")
    print(f"Avertissements : {len(report.warnings)}")
    for error in report.errors[:20]:
        print(f"  [ERREUR] {error}")
    for warning in report.warnings[:20]:
        print(f"  [AVERTISSEMENT] {warning}")
    if report.is_valid:
        print("Contrôle de fuite : OK")
    else:
        print("Contrôle de fuite : ECHEC")
    return 0 if report.is_valid else 1


def cmd_audit_dataset(args: argparse.Namespace) -> int:
    from ml.prefect.vision.dataset_audit import (
        DatasetAuditError,
        audit_dataset,
        export_audit_reports,
        summarize_audit,
    )

    dataset = _resolve_dataset(args.dataset)
    manifest = Path(args.manifest).expanduser() if args.manifest else DEFAULT_MANIFEST
    summary = (
        Path(args.summary).expanduser()
        if getattr(args, "summary", None)
        else None
    )
    params = _namespace_params(args)
    try:
        result = audit_dataset(
            dataset,
            manifest,
            summary_path=summary,
            target_ratios=dict(params.value("audit.target_ratios")),
        )
    except (FileNotFoundError, ValueError, DatasetAuditError) as exc:
        print(f"ERREUR : {exc}")
        return 2

    output_dir = (
        Path(args.output_dir).expanduser()
        if getattr(args, "output_dir", None)
        else DEFAULT_AUDIT_REPORTS
    )
    try:
        paths = export_audit_reports(result, output_dir)
    except OSError as exc:
        print(f"ERREUR d'écriture des rapports : {exc}")
        return 2

    print(summarize_audit(result))
    print("\nRapports générés :")
    for label, path in paths.items():
        print(f"  {label:13s}: {path.resolve()}")
    return 0 if result.is_valid else 1


def cmd_review_annotations(args: argparse.Namespace) -> int:
    from ml.prefect.vision.annotation_review import (
        AnnotationReviewError,
        build_annotation_review,
        export_review_reports,
        summarize_review,
    )

    dataset = _resolve_dataset(args.dataset)
    manifest = Path(args.manifest).expanduser() if args.manifest else DEFAULT_MANIFEST
    corrections = (
        Path(args.corrections).expanduser()
        if getattr(args, "corrections", None)
        else DEFAULT_CORRECTIONS_LOG
    )
    output_dir = (
        Path(args.output_dir).expanduser()
        if getattr(args, "output_dir", None)
        else DEFAULT_REVIEW_REPORTS
    )
    params = _namespace_params(args)
    try:
        result = build_annotation_review(
            dataset,
            manifest_path=manifest,
            corrections_path=corrections,
            ensure_correction_log=bool(getattr(args, "create_log", True)),
            detector_thresholds=_detector_thresholds(params),
        )
    except (FileNotFoundError, ValueError, AnnotationReviewError) as exc:
        print(f"ERREUR : {exc}")
        return 2

    try:
        paths = export_review_reports(result, output_dir)
    except OSError as exc:
        print(f"ERREUR d'écriture des rapports : {exc}")
        return 2

    print(summarize_review(result))
    print("\nRapports générés :")
    for label, path in paths.items():
        print(f"  {label:13s}: {path.resolve()}")
    return 0


def _resolve_build_target(
    args: argparse.Namespace,
    params: PipelineParams,
) -> Path:
    from ml.prefect.vision.dataset_builder import resolve_build_target

    return resolve_build_target(
        version=getattr(args, "version", None),
        output=getattr(args, "output", None),
        processed_vision=params.path("paths.processed_vision"),
    )


def cmd_build_dataset(args: argparse.Namespace) -> int:
    from ml.prefect.vision.dataset_builder import (
        DatasetBuildError,
        build_dataset,
        summarize_build,
    )
    from ml.prefect.vision.grouping import GroupingError

    params = _namespace_params(args)
    source = _resolve_dataset(args.dataset)
    manifest = Path(args.manifest).expanduser() if args.manifest else DEFAULT_MANIFEST
    summary = (
        Path(args.summary).expanduser()
        if getattr(args, "summary", None)
        else None
    )
    try:
        target = _resolve_build_target(args, params)
    except ValueError as exc:
        print(f"ERREUR : {exc}")
        return 2

    try:
        result = build_dataset(
            source,
            manifest,
            target,
            summary_path=summary,
            dry_run=bool(getattr(args, "dry_run", False)),
        )
    except (FileNotFoundError, ValueError, GroupingError, DatasetBuildError, OSError) as exc:
        print(f"ERREUR : {exc}")
        return 2

    print(summarize_build(result))
    if not result.is_valid:
        return 1
    if result.dry_run:
        return 0
    return 0 if result.target_created else 1


def cmd_pipeline_run(args: argparse.Namespace) -> int:
    from ml.prefect.flows.vision_preprocessing_flow import (
        VisionPipelineError,
        format_pipeline_report,
        vision_preprocessing_flow,
    )

    params = _namespace_params(args)
    try:
        report = vision_preprocessing_flow(
            params_path=str(params.source_path),
            version=getattr(args, "version", None),
            output=getattr(args, "output", None),
            skip_build=bool(getattr(args, "skip_build", False)),
            build_dry_run=bool(getattr(args, "dry_run", False)),
        )
        exit_code = 0
    except VisionPipelineError as exc:
        report = exc.report
        exit_code = int(report.get("exit_code", 1)) or 1
    except (ParamsError, OSError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_pipeline_report(report))
    return exit_code


def cmd_experiments_log(args: argparse.Namespace) -> int:
    from ml.prefect.mlflow_utils.tracker import (
        ExperimentError,
        experiment_exit_code,
        format_experiment_record,
        log_experiment,
    )

    params = _namespace_params(args)
    try:
        record = log_experiment(
            args.run_dir,
            params_path=str(params.source_path),
            tracking_dir=getattr(args, "tracking_dir", None),
            mlflow_tracking_uri=getattr(args, "mlflow_uri", None),
            mlflow_experiment=getattr(args, "mlflow_experiment", None),
            disable_mlflow=bool(getattr(args, "no_mlflow", False)),
        )
    except (ExperimentError, FileNotFoundError, ParamsError, OSError) as exc:
        print(f"ERREUR : {exc}")
        return 2

    print(format_experiment_record(record))
    _report_mlflow_warning(record)
    return experiment_exit_code(record)


def cmd_experiments_list(args: argparse.Namespace) -> int:
    from ml.prefect.mlflow_utils.tracker import (
        ExperimentError,
        format_experiment_list,
        load_experiment_records,
    )

    params = _namespace_params(args)
    raw_dir = getattr(args, "tracking_dir", None)
    tracking_dir = (
        Path(raw_dir).expanduser()
        if raw_dir
        else params.path("experiments.tracking_dir")
    )
    if tracking_dir is None:
        print("ERREUR : experiments.tracking_dir est obligatoire.")
        return 2
    try:
        records = load_experiment_records(tracking_dir)
    except (ExperimentError, OSError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_experiment_list(records, tracking_dir=tracking_dir))
    return 0


TRAINING_OVERRIDE_KEYS = (
    "data",
    "model",
    "epochs",
    "imgsz",
    "batch",
    "device",
    "workers",
    "patience",
    "seed",
    "deterministic",
    "amp",
    "cache",
    "optimizer",
    "pretrained",
    "plots",
    "save",
    "save_period",
    "verbose",
    "project",
    "name",
    "exist_ok",
    "resume",
    "resume_checkpoint",
)


def _training_overrides(args: argparse.Namespace) -> dict[str, object]:
    """Ne retient que les options CLI explicitement fournies."""
    overrides: dict[str, object] = {}
    for key in TRAINING_OVERRIDE_KEYS:
        value = getattr(args, key, None)
        if value is not None:
            overrides[key] = value
    return overrides


EVALUATION_OVERRIDE_KEYS = (
    "data",
    "model",
    "split",
    "imgsz",
    "batch",
    "device",
    "workers",
    "conf",
    "iou",
    "plots",
    "save_json",
    "output_dir",
    "name",
    "exist_ok",
)

INFERENCE_OVERRIDE_KEYS = (
    "model",
    "source",
    "imgsz",
    "conf",
    "iou",
    "device",
    "max_det",
    "save",
    "save_txt",
    "save_conf",
    "project",
    "name",
    "exist_ok",
)


def _namespace_overrides(
    args: argparse.Namespace, keys: Sequence[str]
) -> dict[str, object]:
    overrides: dict[str, object] = {}
    for key in keys:
        value = getattr(args, key, None)
        if value is not None:
            overrides[key] = value
    return overrides


def _evaluation_overrides(args: argparse.Namespace) -> dict[str, object]:
    return _namespace_overrides(args, EVALUATION_OVERRIDE_KEYS)


def _inference_overrides(args: argparse.Namespace) -> dict[str, object]:
    return _namespace_overrides(args, INFERENCE_OVERRIDE_KEYS)


def _report_mlflow_warning(record: dict) -> None:
    from ml.prefect.mlflow_utils.tracker import mlflow_tracking_ok

    if mlflow_tracking_ok(record):
        return
    print(
        "\nAVERTISSEMENT : enregistrement local effectué, mais MLflow "
        "n'a pas pu être mis à jour."
    )
    print(
        "Vérifiez l'installation du paquet mlflow et l'URI "
        f"({record.get('mlflow', {}).get('tracking_uri')})."
    )


def cmd_training_plan(args: argparse.Namespace) -> int:
    from ml.prefect.vision.training import (
        TrainingError,
        format_training_plan,
        plan_training,
    )

    params = _namespace_params(args)
    try:
        plan = plan_training(params, overrides=_training_overrides(args))
    except (TrainingError, ParamsError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_training_plan(plan))
    return 0


def cmd_training_run(args: argparse.Namespace) -> int:
    from ml.prefect.flows.vision_training_flow import (
        TrainingFlowError,
        format_training_report,
        vision_training_flow,
    )

    params = _namespace_params(args)
    try:
        report = vision_training_flow(
            params_path=str(params.source_path),
            execute=bool(getattr(args, "execute", False)),
            overrides=_training_overrides(args),
            tracking_dir=getattr(args, "tracking_dir", None),
            mlflow_tracking_uri=getattr(args, "mlflow_uri", None),
            mlflow_experiment=getattr(args, "mlflow_experiment", None),
            disable_mlflow=bool(getattr(args, "no_mlflow", False)),
        )
        exit_code = 0
    except TrainingFlowError as exc:
        report = exc.report
        exit_code = int(report.get("exit_code", 1)) or 1
    except (ParamsError, OSError) as exc:
        print(f"ERREUR : {exc}")
        return 2

    print(format_training_report(report))
    return exit_code


def cmd_evaluation_plan(args: argparse.Namespace) -> int:
    from ml.prefect.vision.evaluation import (
        EvaluationError,
        format_evaluation_plan,
        plan_evaluation,
    )

    params = _namespace_params(args)
    try:
        plan = plan_evaluation(params, overrides=_evaluation_overrides(args))
    except (EvaluationError, ParamsError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_evaluation_plan(plan))
    return 0


def cmd_evaluation_run(args: argparse.Namespace) -> int:
    from ml.prefect.vision.evaluation import (
        EvaluationError,
        execute_evaluation,
        format_evaluation_plan,
        format_evaluation_report,
        plan_evaluation,
    )

    params = _namespace_params(args)
    try:
        plan = plan_evaluation(params, overrides=_evaluation_overrides(args))
    except (EvaluationError, ParamsError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_evaluation_plan(plan))
    if not bool(getattr(args, "execute", False)):
        print(
            "\nMode planification : aucune évaluation lancée.\n"
            "Relancer avec --execute pour évaluer le modèle sur le split gelé."
        )
        return 0
    try:
        report = execute_evaluation(plan)
    except (EvaluationError, OSError) as exc:
        print(f"\nERREUR : {exc}")
        return 1
    print()
    print(format_evaluation_report(report))
    return 0


def cmd_inference_plan(args: argparse.Namespace) -> int:
    from ml.prefect.vision.inference import (
        InferenceError,
        format_inference_plan,
        plan_inference,
    )

    params = _namespace_params(args)
    try:
        plan = plan_inference(params, overrides=_inference_overrides(args))
    except (InferenceError, ParamsError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_inference_plan(plan))
    return 0


def cmd_inference_run(args: argparse.Namespace) -> int:
    from ml.prefect.vision.inference import (
        InferenceError,
        execute_inference,
        format_inference_plan,
        format_inference_report,
        plan_inference,
    )

    params = _namespace_params(args)
    try:
        plan = plan_inference(params, overrides=_inference_overrides(args))
    except (InferenceError, ParamsError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_inference_plan(plan))
    if not bool(getattr(args, "execute", False)):
        print(
            "\nMode planification : aucune inférence lancée.\n"
            "Relancer avec --execute pour produire les prédictions."
        )
        return 0
    try:
        report = execute_inference(plan)
    except (InferenceError, OSError) as exc:
        print(f"\nERREUR : {exc}")
        return 1
    print()
    print(format_inference_report(report))
    return 0


def _models_registry_options(args: argparse.Namespace) -> dict[str, object]:
    params = _namespace_params(args)
    return {
        "root": params.base_dir,
        "registry_dir": getattr(args, "registry_dir", None),
    }


def cmd_models_list(args: argparse.Namespace) -> int:
    from ml.prefect.vision.model_registry import (
        ModelRegistryError,
        format_registry,
        load_registry,
        resolve_registry_dir,
    )

    options = _models_registry_options(args)
    try:
        registry_dir = resolve_registry_dir(**options)
        registry = load_registry(registry_dir)
    except (ModelRegistryError, OSError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_registry(registry, registry_dir=registry_dir))
    return 0


def cmd_models_current(args: argparse.Namespace) -> int:
    from ml.prefect.vision.model_registry import (
        ModelRegistryError,
        active_model,
        format_active_model,
        resolve_registry_dir,
    )

    options = _models_registry_options(args)
    try:
        registry_dir = resolve_registry_dir(**options)
        model = active_model(**options)
    except (ModelRegistryError, OSError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_active_model(model, registry_dir=registry_dir))
    return 0


def cmd_models_deploy(args: argparse.Namespace) -> int:
    from ml.prefect.vision.model_registry import (
        ModelRegistryError,
        deploy_model,
        format_deploy_result,
    )

    options = _models_registry_options(args)
    try:
        result = deploy_model(
            args.weights,
            root=options["root"],
            registry_dir=options["registry_dir"],
            name=getattr(args, "name", None),
            notes=getattr(args, "notes", None),
        )
    except (ModelRegistryError, OSError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_deploy_result(result))
    return 0


def cmd_models_rollback(args: argparse.Namespace) -> int:
    from ml.prefect.vision.model_registry import (
        ModelRegistryError,
        format_rollback_result,
        rollback_model,
    )

    options = _models_registry_options(args)
    try:
        result = rollback_model(
            root=options["root"],
            registry_dir=options["registry_dir"],
            to_version=getattr(args, "to_version", None),
            dry_run=bool(getattr(args, "dry_run", False)),
        )
    except (ModelRegistryError, OSError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_rollback_result(result))
    return 0


def cmd_metrics_show(args: argparse.Namespace) -> int:
    from ml.prefect.mlflow_utils.task_metrics import (
        TaskMetricsError,
        format_task_metrics,
        read_task_runs,
        resolve_metrics_dir,
        summarize_task_runs,
    )

    params = _namespace_params(args)
    metrics_dir = getattr(args, "metrics_dir", None)
    try:
        directory = resolve_metrics_dir(
            root=params.base_dir, metrics_dir=metrics_dir
        )
        records = read_task_runs(
            root=params.base_dir, metrics_dir=metrics_dir
        )
        limit = max(0, min(100, int(getattr(args, "limit", 10))))
    except (TaskMetricsError, OSError, TypeError, ValueError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    summary = summarize_task_runs(records)
    recent = records[-limit:] if limit else []
    print(
        format_task_metrics(
            summary,
            source=str(directory / TASK_METRICS_FILENAME),
            recent=recent,
        )
    )
    return 0


def cmd_deployments_register(args: argparse.Namespace) -> int:
    from ml.prefect.deployments import (
        DEFAULT_WORK_POOL,
        DeploymentError,
        deployment_specs,
        format_deployment_results,
        format_deployment_specs,
        register_deployments,
    )

    params = _namespace_params(args)
    repo_root = getattr(args, "repo_root", None) or params.base_dir
    work_pool = getattr(args, "work_pool", None) or DEFAULT_WORK_POOL
    dry_run = bool(getattr(args, "dry_run", False))
    try:
        specs = deployment_specs(repo_root)
        if dry_run:
            print(
                format_deployment_specs(
                    specs,
                    work_pool_name=work_pool,
                    dry_run=True,
                )
            )
            return 0
        results = register_deployments(
            repo_root=repo_root, work_pool_name=work_pool
        )
    except DeploymentError as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_deployment_results(results))
    return 0


def _add_dataset_argument(
    parser: argparse.ArgumentParser, params: PipelineParams
) -> None:
    parser.add_argument(
        "--dataset",
        default=_path_default(params, "paths.dataset"),
        help=(
            "Dataset YOLO préparé (défaut params.yaml paths.dataset : "
            f"{params.path('paths.dataset')})"
        ),
    )


def _add_grouping_arguments(
    parser: argparse.ArgumentParser, params: PipelineParams
) -> None:
    _add_dataset_argument(parser, params)
    parser.add_argument(
        "--near-duplicates",
        default=_path_default(params, "paths.near_duplicates"),
        help=(
            "CSV des quasi-doublons pHash (défaut params.yaml "
            "paths.near_duplicates ; passer 'none' pour désactiver)"
        ),
    )
    parser.add_argument(
        "--physical-groups",
        default=_path_default(params, "paths.physical_groups"),
        help=(
            "CSV des groupes physiques (défaut params.yaml "
            "paths.physical_groups ; passer 'none' pour désactiver)"
        ),
    )
    parser.add_argument(
        "--grouping-decisions",
        default=_path_default(params, "paths.grouping_decisions"),
        help=(
            "CSV des décisions manuelles par paire (défaut params.yaml "
            "paths.grouping_decisions ; passer 'none' pour désactiver)"
        ),
    )
    parser.add_argument(
        "--near-duplicate-max-distance",
        type=int,
        default=int(params.value("grouping.near_duplicate_max_distance")),
        help=(
            "Distance de Hamming pHash maximale pour un quasi-doublon "
            "(défaut params.yaml grouping.near_duplicate_max_distance)"
        ),
    )
    parser.add_argument(
        "--filename-heuristic",
        action=argparse.BooleanOptionalAction,
        default=bool(params.value("grouping.use_filename_heuristic")),
        help=(
            "Active/désactive le regroupement par identifiant dans le nom "
            "de fichier (défaut params.yaml grouping.use_filename_heuristic)"
        ),
    )


def _add_grouping_output_argument(
    parser: argparse.ArgumentParser, params: PipelineParams
) -> None:
    parser.add_argument(
        "--output-dir",
        default=_path_default(params, "paths.grouping_reports"),
        help=(
            "Dossier des rapports (défaut params.yaml "
            "paths.grouping_reports)"
        ),
    )


def _add_build_grouping_arguments(
    parser: argparse.ArgumentParser, params: PipelineParams
) -> None:
    _add_grouping_arguments(parser, params)
    _add_grouping_output_argument(parser, params)


def _add_build_split_arguments(
    parser: argparse.ArgumentParser, params: PipelineParams
) -> None:
    _add_grouping_arguments(parser, params)
    parser.add_argument(
        "--output",
        default=_path_default(params, "paths.manifest"),
        help="Manifeste CSV de sortie (défaut params.yaml paths.manifest)",
    )
    parser.add_argument(
        "--summary",
        default=_path_default(params, "paths.summary") or None,
        help=(
            "Résumé JSON de sortie (défaut params.yaml paths.summary ; "
            "null => <manifeste>_summary.json)"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(params.value("split.seed")),
        help="Graine de l'optimisation (défaut params.yaml split.seed)",
    )
    parser.add_argument(
        "--restarts",
        type=int,
        default=int(params.value("split.restarts")),
        help="Nombre de redémarrages (défaut params.yaml split.restarts)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=int(params.value("split.max_iterations")),
        help=(
            "Itérations maximales par redémarrage "
            "(défaut params.yaml split.max_iterations)"
        ),
    )


def _add_check_split_arguments(
    parser: argparse.ArgumentParser, params: PipelineParams
) -> None:
    parser.add_argument(
        "--manifest",
        default=_path_default(params, "paths.manifest"),
        help="Manifeste CSV à vérifier (défaut params.yaml paths.manifest)",
    )


def _add_audit_dataset_arguments(
    parser: argparse.ArgumentParser, params: PipelineParams
) -> None:
    _add_dataset_argument(parser, params)
    parser.add_argument(
        "--manifest",
        default=_path_default(params, "paths.manifest"),
        help="Manifeste CSV à auditer (défaut params.yaml paths.manifest)",
    )
    parser.add_argument(
        "--summary",
        default=_path_default(params, "paths.summary") or None,
        help=(
            "Résumé JSON à contrôler (défaut params.yaml paths.summary ; "
            "null => <manifeste>_summary.json s'il existe)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=_path_default(params, "paths.audit_reports"),
        help="Dossier des rapports (défaut params.yaml paths.audit_reports)",
    )


def _add_review_annotations_arguments(
    parser: argparse.ArgumentParser, params: PipelineParams
) -> None:
    _add_dataset_argument(parser, params)
    parser.add_argument(
        "--manifest",
        default=_path_default(params, "paths.manifest"),
        help=(
            "Manifeste CSV de référence (défaut params.yaml paths.manifest)"
        ),
    )
    parser.add_argument(
        "--corrections",
        default=_path_default(params, "paths.annotation_corrections"),
        help=(
            "Journal CSV des corrections humaines (défaut params.yaml "
            "paths.annotation_corrections ; jamais modifié s'il existe)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=_path_default(params, "paths.review_reports"),
        help="Dossier des rapports (défaut params.yaml paths.review_reports)",
    )
    parser.add_argument(
        "--create-log",
        action=argparse.BooleanOptionalAction,
        default=bool(params.value("review.create_correction_log")),
        help=(
            "Crée le journal de correction s'il est absent "
            "(défaut params.yaml review.create_correction_log)"
        ),
    )


def _add_build_dataset_arguments(
    parser: argparse.ArgumentParser, params: PipelineParams
) -> None:
    _add_dataset_argument(parser, params)
    parser.add_argument(
        "--manifest",
        default=_path_default(params, "paths.manifest"),
        help="Manifeste CSV validé (défaut params.yaml paths.manifest)",
    )
    parser.add_argument(
        "--summary",
        default=_path_default(params, "paths.summary") or None,
        help=(
            "Résumé JSON du manifeste (défaut params.yaml paths.summary ; "
            "null => <manifeste>_summary.json s'il existe)"
        ),
    )
    target_group = parser.add_mutually_exclusive_group()
    version = params.value("build_dataset.version")
    output = params.path("build_dataset.output")
    target_group.add_argument(
        "--version",
        default=str(version) if version else None,
        help=(
            "Nouvelle version à créer (ex. v3) sous "
            f"{params.path('paths.processed_vision')}; v1 et v2 sont refusées "
            "(défaut params.yaml build_dataset.version)"
        ),
    )
    target_group.add_argument(
        "--output",
        default=str(output) if output else None,
        help=(
            "Dossier cible explicite (doit ne pas exister ; défaut "
            "params.yaml build_dataset.output)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Contrôle tout le plan sans écrire aucun fichier",
    )


def _add_detect_anomalies_arguments(
    parser: argparse.ArgumentParser, params: PipelineParams
) -> None:
    _add_dataset_argument(parser, params)
    parser.add_argument(
        "--output",
        default=_path_default(params, "paths.anomaly_csv"),
        help="CSV de sortie (défaut params.yaml paths.anomaly_csv)",
    )


BUILTIN_SPECS: dict[
    str,
    tuple[
        str,
        Callable[[argparse.ArgumentParser, PipelineParams], None],
        Callable[[argparse.Namespace], int],
    ],
] = {
    "validate-annotations": (
        "Valide structurellement les annotations YOLO du dataset préparé",
        _add_dataset_argument,
        cmd_validate_annotations,
    ),
    "detect-anomalies": (
        "Détecte les anomalies géométriques des annotations",
        _add_detect_anomalies_arguments,
        cmd_detect_anomalies,
    ),
    "build-grouping": (
        "Construit les groupes physiques + quasi-doublons et les rapports d'audit",
        _add_build_grouping_arguments,
        cmd_build_grouping,
    ),
    "build-split-manifest": (
        "Construit le manifeste de split déterministe sans fuite de groupe",
        _add_build_split_arguments,
        cmd_build_split_manifest,
    ),
    "check-split-manifest": (
        "Vérifie qu'un manifeste de split ne contient aucune fuite",
        _add_check_split_arguments,
        cmd_check_split_manifest,
    ),
    "audit-dataset": (
        "Audite le manifeste, les distributions et les transitions source -> candidat",
        _add_audit_dataset_arguments,
        cmd_audit_dataset,
    ),
    "review-annotations": (
        "Construit la file de revue des annotations et le journal de correction",
        _add_review_annotations_arguments,
        cmd_review_annotations,
    ),
    "build-dataset": (
        "Matérialise un manifeste validé dans une nouvelle version de dataset",
        _add_build_dataset_arguments,
        cmd_build_dataset,
    ),
}


def build_builtin_parser(
    name: str, params: PipelineParams | None = None
) -> argparse.ArgumentParser:
    effective = params if params is not None else load_params(DEFAULT_PARAMS)
    description, add_arguments, _ = BUILTIN_SPECS[name]
    parser = argparse.ArgumentParser(
        prog=f"main.py {name}", description=description
    )
    add_arguments(parser, effective)
    return parser


# ----------------------------------------------------------------------
# Lancement des scripts
# ----------------------------------------------------------------------
def _launch_spec(
    spec: ScriptSpec,
    extra_args: Sequence[str],
    params: PipelineParams | None = None,
) -> int:
    effective = params if params is not None else load_params(DEFAULT_PARAMS)
    if spec.builtin:
        parser = build_builtin_parser(spec.builtin, effective)
        try:
            namespace = parser.parse_args(list(extra_args))
        except SystemExit as exc:
            return int(exc.code or 0)
        namespace._params = effective
        try:
            return int(BUILTIN_SPECS[spec.builtin][2](namespace))
        except KeyboardInterrupt:
            print("\nInterrompu par l'utilisateur.")
            return 130

    assert spec.path is not None
    script_path = ROOT / spec.path
    if not script_path.is_file():
        print(f"ERREUR : script introuvable : {script_path}")
        return 2

    cmd = [sys.executable, str(script_path), *extra_args]
    cwd = ROOT / spec.cwd if spec.cwd else ROOT
    env = os.environ.copy()
    python_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(ROOT) + (os.pathsep + python_path if python_path else "")
    )
    env.setdefault("PYTHONUTF8", "1")
    print(f"> [{spec.name}] {spec.path}" + (f" {' '.join(extra_args)}" if extra_args else ""))
    print(f"  cwd : {cwd}")
    try:
        completed = subprocess.run(cmd, cwd=str(cwd), env=env)
    except KeyboardInterrupt:
        print("\nInterrompu par l'utilisateur.")
        return 130
    return completed.returncode


def _filter_specs(
    specs: Sequence[ScriptSpec],
    *,
    category: str | None = None,
    label: str | None = None,
    service: str | None = None,
) -> list[ScriptSpec]:
    selected = list(specs)
    if category:
        selected = [spec for spec in selected if spec.category == category]
    if label:
        wanted = label.strip().lower()
        selected = [spec for spec in selected if wanted in spec.labels]
    if service:
        wanted = service.strip().lower()
        selected = [spec for spec in selected if wanted in spec.services]
    return selected


def _filter_command_labels(
    entries: Sequence[CommandLabel],
    *,
    label: str | None = None,
    service: str | None = None,
) -> list[CommandLabel]:
    selected = list(entries)
    if label:
        wanted = label.strip().lower()
        selected = [entry for entry in selected if wanted in entry.labels]
    if service:
        wanted = service.strip().lower()
        selected = [entry for entry in selected if wanted in entry.services]
    return selected


def _print_scripts(specs: Sequence[ScriptSpec]) -> None:
    if not specs:
        print("Aucun script ne correspond au filtre.")
        return
    width = max(len(spec.name) for spec in specs)
    cat_width = max(len(spec.category) for spec in specs)
    label_width = max(len(",".join(spec.labels)) for spec in specs)
    print(
        f"{'NOM':<{width}}  {'CATEGORIE':<{cat_width}}  "
        f"{'LABELS':<{label_width}}  DRAPEAUX    DESCRIPTION"
    )
    print("-" * (width + cat_width + label_width + 74))
    for spec in specs:
        flags = []
        if spec.heavy:
            flags.append("heavy")
        if spec.protected:
            flags.append("protected")
        flag_text = ",".join(flags) if flags else "-"
        labels_text = ",".join(spec.labels) if spec.labels else "-"
        print(
            f"{spec.name:<{width}}  {spec.category:<{cat_width}}  "
            f"{labels_text:<{label_width}}  {flag_text:<10}  "
            f"{spec.description}"
        )


def cmd_scripts_list(args: argparse.Namespace) -> int:
    specs = _filter_specs(
        SCRIPTS,
        category=getattr(args, "category", None),
        label=getattr(args, "label", None),
        service=getattr(args, "service", None),
    )
    _print_scripts(specs)
    print(
        "\nNote : les scripts 'heavy' et 'protected' ne sont pas lancés par "
        "defaut avec 'scripts run-all'. Utilisez --include-heavy / "
        "--include-protected pour les inclure. Filtres : --category, "
        "--label, --service."
    )
    return 0


def _print_command_labels(entries: Sequence[CommandLabel]) -> None:
    if not entries:
        print("Aucune commande ne correspond au filtre.")
        return
    commands = [f"python main.py {entry.command}" for entry in entries]
    labels = [",".join(entry.labels) for entry in entries]
    services = [",".join(entry.services) for entry in entries]
    cmd_width = max(len(value) for value in commands)
    label_width = max(len(value) for value in labels)
    service_width = max(len(value) for value in services)
    print(
        f"{'COMMANDE':<{cmd_width}}  {'LABELS':<{label_width}}  "
        f"{'SERVICES':<{service_width}}  UTILISATION"
    )
    print("-" * (cmd_width + label_width + service_width + 62))
    for command, label_text, service_text, entry in zip(
        commands, labels, services, entries
    ):
        print(
            f"{command:<{cmd_width}}  {label_text:<{label_width}}  "
            f"{service_text:<{service_width}}  {entry.purpose}"
        )


def cmd_labels(args: argparse.Namespace) -> int:
    entries = _filter_command_labels(
        COMMAND_LABELS,
        label=getattr(args, "label", None),
        service=getattr(args, "service", None),
    )
    _print_command_labels(entries)
    print(
        "\nNote : les scripts du registre sont listés avec leurs labels par "
        "'python main.py scripts list' (filtres --label / --service)."
    )
    return 0


def cmd_scripts_run(args: argparse.Namespace) -> int:
    spec = SCRIPTS_BY_NAME.get(args.name)
    if spec is None:
        print(f"ERREUR : script inconnu : {args.name}")
        print("Utilisez 'python main.py scripts list' pour voir les noms.")
        return 2
    extra = list(args.args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    return _launch_spec(spec, extra, _namespace_params(args))


def _build_dataset_requested(params: PipelineParams) -> bool:
    if params.value("build_dataset.version") is not None:
        return True
    return params.path("build_dataset.output") is not None


def cmd_scripts_run_all(args: argparse.Namespace) -> int:
    params = _namespace_params(args)
    specs = _filter_specs(
        SCRIPTS,
        category=getattr(args, "category", None),
        label=getattr(args, "label", None),
        service=getattr(args, "service", None),
    )

    selected: list[ScriptSpec] = []
    skipped: list[tuple[ScriptSpec, str]] = []
    for spec in specs:
        reasons = []
        if spec.heavy and not args.include_heavy:
            reasons.append("heavy")
        if spec.protected and not args.include_protected:
            reasons.append("protected")
        if spec.builtin == "build-dataset" and not _build_dataset_requested(
            params
        ):
            reasons.append("sans cible")
        if reasons:
            skipped.append((spec, ",".join(reasons)))
        else:
            selected.append(spec)

    print("=" * 62)
    print("EXECUTION DES SCRIPTS - AEROSENSE ML")
    print("=" * 62)
    print(f"Sélectionnés : {len(selected)} | Ignorés : {len(skipped)}")
    for spec, reason in skipped:
        print(f"  [IGNORE:{reason}] {spec.name}")
    if args.dry_run:
        print("\nMode --dry-run : aucun script exécuté.")
        for spec in selected:
            print(f"  [A_EXECUTER] {spec.name}")
        return 0

    results: list[tuple[str, int]] = []
    for index, spec in enumerate(selected, start=1):
        print("\n" + "=" * 62)
        print(f"[{index}/{len(selected)}] {spec.name} - {spec.description}")
        print("=" * 62)
        code = _launch_spec(spec, [], params)
        results.append((spec.name, code))
        print(f"--> code de sortie : {code}")

    failures = [(name, code) for name, code in results if code != 0]
    print("\n" + "=" * 62)
    print("SYNTHESE")
    print("=" * 62)
    print(f"Réussis : {len(results) - len(failures)}/{len(results)}")
    for name, code in failures:
        print(f"  [ECHEC] {name} (code {code})")
    return 0 if not failures else 1


# ----------------------------------------------------------------------
# Tests unitaires
# ----------------------------------------------------------------------
def _test_module_names() -> list[str]:
    tests_dir = ROOT / "tests"
    if not tests_dir.is_dir():
        return []
    return sorted(
        path.stem[len("test_"):]
        for path in tests_dir.glob("test_*.py")
        if path.is_file()
    )


def _load_test_suite(names: Sequence[str], pattern: str = "test_*.py"):
    loader = unittest.TestLoader()
    tests_dir = ROOT / "tests"
    if not tests_dir.is_dir():
        raise FileNotFoundError(f"Dossier de tests introuvable : {tests_dir}")

    if not names:
        return loader.discover(
            str(tests_dir),
            pattern=pattern,
            top_level_dir=str(ROOT),
        )

    suite = unittest.TestSuite()
    for raw_name in names:
        module_short = raw_name.strip()
        if module_short.endswith(".py"):
            module_short = module_short[:-3]
        if module_short.startswith("test_"):
            module_short = module_short[len("test_"):]
        module_name = f"tests.test_{module_short}"
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            raise ValueError(
                f"Module de test introuvable : {module_name} ({exc})"
            ) from exc
        suite.addTests(loader.loadTestsFromModule(module))
    return suite


def cmd_tests_list(args: argparse.Namespace) -> int:
    names = _test_module_names()
    if not names:
        print("Aucun test trouvé dans tests/.")
        return 0
    print("Tests unitaires disponibles (dossier tests/) :")
    for name in names:
        module = importlib.import_module(f"tests.test_{name}")
        doc = (module.__doc__ or "").strip().splitlines()
        summary = doc[0] if doc else ""
        print(f"  - {name:<24} {summary}")
    print("\nLancement : python main.py tests run [noms...]")
    return 0


def cmd_tests_run(args: argparse.Namespace) -> int:
    try:
        suite = _load_test_suite(getattr(args, "names", []))
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    verbosity = 2 if getattr(args, "verbose", False) else 1
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    print(
        f"\nTests exécutés : {result.testsRun} | échecs : "
        f"{len(result.failures)} | erreurs : {len(result.errors)} | "
        f"ignorés : {len(result.skipped)}"
    )
    return 0 if result.wasSuccessful() else 1


# ----------------------------------------------------------------------
# Paramètres (params.yaml)
# ----------------------------------------------------------------------
def cmd_params_show(args: argparse.Namespace) -> int:
    params = _namespace_params(args)
    print("PARAMÈTRES - AEROSENSE ML")
    print("=" * 68)
    print(f"Fichier : {params.source_path}")
    print(f"SHA-256 : {params.sha256}")
    print()
    print(format_params(params))
    return 0


def cmd_params_check(args: argparse.Namespace) -> int:
    params = _namespace_params(args)
    print(f"Paramètres valides : {params.source_path}")
    print(f"SHA-256            : {params.sha256}")
    return 0


def cmd_sensors_prepare(args: argparse.Namespace) -> int:
    from ml.prefect.temporal.sensor_prepare import (
        SensorPrepareError,
        format_prepare_result,
        prepare_ae_features,
    )

    params = _namespace_params(args)
    raw_dir = (
        Path(args.raw_dir).expanduser()
        if getattr(args, "raw_dir", None)
        else params.path("sensors.ae_features_dir")
    )
    processed_dir = (
        Path(args.processed_dir).expanduser()
        if getattr(args, "processed_dir", None)
        else params.path("sensors.processed_dir")
    )
    if raw_dir is None or processed_dir is None:
        print("ERREUR : chemins sensors.ae_features_dir/processed_dir obligatoires.")
        return 2
    try:
        result = prepare_ae_features(
            raw_dir,
            processed_dir,
            matlab=getattr(args, "matlab", "matlab"),
            dry_run=bool(getattr(args, "dry_run", False)),
            force=bool(getattr(args, "force", False)),
        )
    except (SensorPrepareError, OSError, ValueError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_prepare_result(result))
    return 0


def cmd_sensors_explore(args: argparse.Namespace) -> int:
    from ml.prefect.temporal.sensor_data import (
        SensorDataError,
        atomic_write_json,
        build_exploration_report,
        format_exploration_report,
    )

    params = _namespace_params(args)
    ae_features_dir = params.path("sensors.ae_features_dir")
    ae_signals_dir = params.path("sensors.ae_signals_dir")
    shm_file = params.path("sensors.shm_file")
    processed_dir = params.path("sensors.processed_dir")
    reports_dir = params.path("sensors.reports_dir")
    if (
        ae_features_dir is None
        or ae_signals_dir is None
        or shm_file is None
        or processed_dir is None
        or reports_dir is None
    ):
        print("ERREUR : chemins sensors incomplets dans params.yaml.")
        return 2
    output = (
        Path(args.output).expanduser().resolve()
        if getattr(args, "output", None)
        else reports_dir / "exploration" / "sensor_exploration.json"
    )
    try:
        report = build_exploration_report(
            ae_features_dir=ae_features_dir,
            ae_signals_dir=ae_signals_dir,
            shm_file=shm_file,
            processed_dir=processed_dir,
            shm_window_seconds=float(params.value("sensors.shm.window_seconds")),
            shm_overlap=float(params.value("sensors.shm.overlap")),
            params_sha256=params.sha256,
        )
        atomic_write_json(output, report)
    except (SensorDataError, OSError, ValueError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_exploration_report(report))
    print(f"\nRapport JSON : {output}")
    processed = report.get("processed_ae", {})
    validation = processed.get("validation") if isinstance(processed, dict) else None
    if isinstance(validation, dict) and not validation.get("is_valid", True):
        return 1
    return 0


def cmd_sensors_baseline_plan(args: argparse.Namespace) -> int:
    from ml.prefect.temporal.sensor_baseline import (
        BaselineError,
        format_baseline_plan,
        plan_sensor_baseline,
    )

    params = _namespace_params(args)
    try:
        plan = plan_sensor_baseline(
            params,
            name=getattr(args, "name", None),
            output_path=getattr(args, "output", None),
        )
    except (BaselineError, KeyError, OSError, ValueError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_baseline_plan(plan))
    return 0


def cmd_sensors_baseline_run(args: argparse.Namespace) -> int:
    from ml.prefect.temporal.sensor_baseline import (
        BaselineError,
        format_baseline_result,
        run_sensor_baseline,
    )
    from ml.prefect.temporal.sensor_data import SensorDataError

    params = _namespace_params(args)
    try:
        result = run_sensor_baseline(
            params,
            execute=bool(getattr(args, "execute", False)),
            name=getattr(args, "name", None),
            output_path=getattr(args, "output", None),
            overwrite=bool(getattr(args, "overwrite", False)),
            tracking_dir=getattr(args, "tracking_dir", None),
            mlflow_tracking_uri=getattr(args, "mlflow_uri", None),
            mlflow_experiment=getattr(args, "mlflow_experiment", None),
            disable_mlflow=bool(getattr(args, "no_mlflow", False)),
        )
    except (BaselineError, SensorDataError, KeyError, OSError, ValueError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_baseline_result(result))
    return int(result.get("exit_code", 0) or 0)


def cmd_sensors_sequence_plan(args: argparse.Namespace) -> int:
    from ml.prefect.temporal.sensor_sequence import (
        SequenceError,
        format_sequence_plan,
        plan_sensor_sequence,
    )

    params = _namespace_params(args)
    try:
        plan = plan_sensor_sequence(
            params,
            name=getattr(args, "name", None),
            architecture=getattr(args, "architecture", None),
            output_path=getattr(args, "output", None),
            device=getattr(args, "device", None),
        )
    except (SequenceError, KeyError, OSError, ValueError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_sequence_plan(plan))
    return 0


def cmd_sensors_sequence_run(args: argparse.Namespace) -> int:
    from ml.prefect.temporal.sensor_data import SensorDataError
    from ml.prefect.temporal.sensor_sequence import (
        SequenceError,
        format_sequence_result,
        run_sensor_sequence,
    )

    params = _namespace_params(args)
    try:
        result = run_sensor_sequence(
            params,
            execute=bool(getattr(args, "execute", False)),
            name=getattr(args, "name", None),
            architecture=getattr(args, "architecture", None),
            output_path=getattr(args, "output", None),
            device=getattr(args, "device", None),
            overwrite=bool(getattr(args, "overwrite", False)),
            tracking_dir=getattr(args, "tracking_dir", None),
            mlflow_tracking_uri=getattr(args, "mlflow_uri", None),
            mlflow_experiment=getattr(args, "mlflow_experiment", None),
            disable_mlflow=bool(getattr(args, "no_mlflow", False)),
        )
    except (SequenceError, SensorDataError, KeyError, OSError, ValueError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    print(format_sequence_result(result))
    return int(result.get("exit_code", 0) or 0)


def _extract_params_option(argv: Sequence[str]) -> tuple[str | None, list[str]]:
    """Extrait ``--params`` (avant ``--``) et retourne (chemin, argv nettoyé)."""
    cleaned: list[str] = []
    selected: str | None = None
    index = 0
    tokens = list(argv)
    while index < len(tokens):
        token = tokens[index]
        if token == "--":
            cleaned.extend(tokens[index:])
            break
        if token == "--params":
            if index + 1 >= len(tokens) or tokens[index + 1].startswith("--"):
                raise ParamsError(
                    "Option --params : chemin de fichier manquant."
                )
            selected = tokens[index + 1]
            index += 2
            continue
        if token.startswith("--params="):
            value = token.split("=", 1)[1].strip()
            if not value:
                raise ParamsError(
                    "Option --params : chemin de fichier manquant."
                )
            selected = value
            index += 1
            continue
        cleaned.append(token)
        index += 1
    return selected, cleaned


def _add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data",
        default=None,
        help="Chemin du data.yaml (prioritaire sur training.data)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Poids ou modèle de départ (prioritaire sur training.model)",
    )
    for option, key in (
        ("--epochs", "training.epochs"),
        ("--imgsz", "training.imgsz"),
        ("--batch", "training.batch"),
        ("--workers", "training.workers"),
        ("--patience", "training.patience"),
        ("--seed", "training.seed"),
        ("--save-period", "training.save_period"),
    ):
        parser.add_argument(
            option,
            type=int,
            default=None,
            help=f"Surcharge {key}",
        )
    parser.add_argument(
        "--device",
        default=None,
        help="Device Ultralytics (0, cpu, ...) ; surcharge training.device",
    )
    parser.add_argument(
        "--optimizer",
        default=None,
        help="Optimiseur (auto, AdamW, SGD, ...) ; surcharge training.optimizer",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="Dossier projet des runs (prioritaire sur training.project)",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Nom du run (prioritaire sur training.name)",
    )
    parser.add_argument(
        "--resume-checkpoint",
        default=None,
        help=(
            "Checkpoint de reprise (ex. .../weights/last.pt) ; utilisé avec "
            "--resume"
        ),
    )
    for option, dest in (
        ("--deterministic", "deterministic"),
        ("--amp", "amp"),
        ("--cache", "cache"),
        ("--pretrained", "pretrained"),
        ("--plots", "plots"),
        ("--save", "save"),
        ("--verbose", "verbose"),
        ("--resume", "resume"),
        ("--exist-ok", "exist_ok"),
    ):
        parser.add_argument(
            option,
            dest=dest,
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"Surcharge training.{dest}",
        )
    parser.add_argument(
        "--tracking-dir",
        default=None,
        help=(
            "Dossier des enregistrements JSON locaux après --execute "
            "(défaut params.yaml experiments.tracking_dir)"
        ),
    )
    parser.add_argument(
        "--mlflow-uri",
        default=None,
        help=(
            "URI MLflow pour l'enregistrement après --execute (prioritaire "
            "sur experiments.mlflow_tracking_uri et MLFLOW_TRACKING_URI)"
        ),
    )
    parser.add_argument(
        "--mlflow-experiment",
        default=None,
        help="Nom de l'expérience MLflow (défaut experiments.mlflow_experiment)",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Écrire uniquement le JSON local après --execute, sans MLflow",
    )


def _add_evaluation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data",
        default=None,
        help="Chemin du data.yaml (prioritaire sur evaluation.data)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Poids entraîné à évaluer (prioritaire sur evaluation.model)",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Split gelé à évaluer : train, val ou test (défaut evaluation.split)",
    )
    for option, key in (
        ("--imgsz", "evaluation.imgsz"),
        ("--batch", "evaluation.batch"),
        ("--workers", "evaluation.workers"),
    ):
        parser.add_argument(
            option,
            type=int,
            default=None,
            help=f"Surcharge {key}",
        )
    parser.add_argument(
        "--device",
        default=None,
        help="Device Ultralytics (0, cpu, ...) ; surcharge evaluation.device",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Seuil de confiance dans [0, 1] ; surcharge evaluation.conf",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=None,
        help="Seuil IoU dans ]0, 1] ; surcharge evaluation.iou",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Dossier des rapports JSON ; surcharge evaluation.output_dir",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Nom du rapport ; surcharge evaluation.name",
    )
    for option, dest in (
        ("--plots", "plots"),
        ("--save-json", "save_json"),
        ("--exist-ok", "exist_ok"),
    ):
        parser.add_argument(
            option,
            dest=dest,
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"Surcharge evaluation.{dest}",
        )


def _add_inference_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=None,
        help="Poids entraîné (prioritaire sur inference.model)",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Image ou dossier source (prioritaire sur inference.source)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Taille d'image ; surcharge inference.imgsz",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device Ultralytics (0, cpu, ...) ; surcharge inference.device",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Seuil de confiance dans [0, 1] ; surcharge inference.conf",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=None,
        help="Seuil IoU dans ]0, 1] ; surcharge inference.iou",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=None,
        help="Nombre maximal de détections ; surcharge inference.max_det",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="Dossier projet des prédictions ; surcharge inference.project",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Nom du dossier de sortie ; surcharge inference.name",
    )
    for option, dest in (
        ("--save", "save"),
        ("--save-txt", "save_txt"),
        ("--save-conf", "save_conf"),
        ("--exist-ok", "exist_ok"),
    ):
        parser.add_argument(
            option,
            dest=dest,
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"Surcharge inference.{dest}",
        )


# ----------------------------------------------------------------------
# Construction du parseur
# ----------------------------------------------------------------------
def build_parser(
    params: PipelineParams | None = None,
) -> argparse.ArgumentParser:
    effective = params if params is not None else load_params(DEFAULT_PARAMS)
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Point d'entrée unique AeroSense_ML : scripts, tests, pipeline "
            "vision, entraînement, évaluation, inférence YOLO et expériences."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exemples :\n"
            "  python main.py scripts list\n"
            "  python main.py scripts run validate-annotations\n"
            "  python main.py scripts run audit-yolo\n"
            "  python main.py scripts run build-grouping -- --help\n"
            "  python main.py scripts run-all\n"
            "  python main.py scripts run-all --category pipeline\n"
            "  python main.py tests list\n"
            "  python main.py tests run\n"
            "  python main.py tests run grouping split_builder\n"
            "  python main.py pipeline run\n"
            "  python main.py pipeline run --version v3 --dry-run\n"
            "  python main.py experiments log --run-dir runs/vision/yolo11n_baseline-2\n"
            "  python main.py experiments list\n"
            "  python main.py training plan\n"
            "  python main.py training run\n"
            "  python main.py training run --execute\n"
            "  python main.py training run --resume --execute\n"
            "  python main.py evaluation plan\n"
            "  python main.py evaluation run --execute\n"
            "  python main.py inference plan\n"
            "  python main.py inference run --execute\n"
            "  python main.py models deploy runs/vision/yolo11n_baseline-2/weights/best.pt\n"
            "  python main.py models list\n"
            "  python main.py models current\n"
            "  python main.py models rollback --to v1\n"
            "  python main.py sensors prepare --dry-run\n"
            "  python main.py sensors explore\n"
            "  python main.py sensors baseline plan\n"
            "  python main.py sensors baseline run --execute\n"
            "  python main.py sensors sequence plan\n"
            "  python main.py sensors sequence run --execute --architecture cnn1d\n"
            "  python main.py metrics show\n"
            "  python main.py deployments register --dry-run\n"
            "  python main.py deployments register\n"
            "  python main.py params show\n"
            "  python main.py params check\n"
            "  python main.py labels\n"
            "  python main.py labels --service mlflow\n"
            "  python main.py scripts list --label audit\n"
            "  python main.py --params params.yaml build-split-manifest\n"
        ),
    )
    parser.add_argument(
        "--params",
        metavar="FICHIER",
        default=str(effective.source_path),
        help=(
            "Fichier de paramètres YAML "
            f"(défaut : {DEFAULT_PARAMS}) ; les options CLI ont priorité"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- scripts ------------------------------------------------------
    scripts_parser = subparsers.add_parser(
        "scripts",
        help="Lister, exécuter ou exécuter en lot les scripts du dépôt",
    )
    scripts_sub = scripts_parser.add_subparsers(
        dest="scripts_command", required=True
    )

    scripts_list = scripts_sub.add_parser(
        "list", help="Lister les scripts enregistrés avec leurs labels"
    )
    scripts_list.add_argument("--category", default=None)
    scripts_list.add_argument(
        "--label",
        default=None,
        help="Filtrer par label (ex. pipeline, audit, visualisation, local)",
    )
    scripts_list.add_argument(
        "--service",
        default=None,
        help="Filtrer par service Docker Compose ou 'local'",
    )
    scripts_list.set_defaults(handler=cmd_scripts_list)

    scripts_run = scripts_sub.add_parser(
        "run", help="Exécuter un script (les arguments après -- lui sont transmis)"
    )
    scripts_run.add_argument("name", help="Nom du script dans le registre")
    scripts_run.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Arguments transmis au script (précédés de -- si nécessaire)",
    )
    scripts_run.set_defaults(handler=cmd_scripts_run)

    scripts_run_all = scripts_sub.add_parser(
        "run-all",
        help="Exécuter tous les scripts non protégés (hors heavy/protected par défaut)",
    )
    scripts_run_all.add_argument("--category", default=None)
    scripts_run_all.add_argument(
        "--label",
        default=None,
        help="Limiter aux scripts portant ce label (ex. pipeline, audit)",
    )
    scripts_run_all.add_argument(
        "--service",
        default=None,
        help="Limiter aux scripts associés à ce service (ex. local)",
    )
    scripts_run_all.add_argument(
        "--include-heavy",
        action="store_true",
        help="Inclure les scripts coûteux (entraînement, comparaisons massives)",
    )
    scripts_run_all.add_argument(
        "--include-protected",
        action="store_true",
        help="Inclure les scripts qui réécrivent des datasets/manifestes historiques",
    )
    scripts_run_all.add_argument(
        "--dry-run",
        action="store_true",
        help="Afficher ce qui serait exécuté sans lancer",
    )
    scripts_run_all.set_defaults(handler=cmd_scripts_run_all)

    # --- tests --------------------------------------------------------
    tests_parser = subparsers.add_parser(
        "tests",
        help="Lister ou exécuter les tests unitaires (dossier tests/)",
    )
    tests_sub = tests_parser.add_subparsers(dest="tests_command", required=True)

    tests_list = tests_sub.add_parser("list", help="Lister les modules de test")
    tests_list.set_defaults(handler=cmd_tests_list)

    tests_run = tests_sub.add_parser(
        "run", help="Exécuter tous les tests ou les modules nommés"
    )
    tests_run.add_argument(
        "names",
        nargs="*",
        help="Noms courts des modules (ex : grouping split_builder) ; vide = tous",
    )
    tests_run.add_argument(
        "-v", "--verbose", action="store_true", help="Sortie détaillée"
    )
    tests_run.set_defaults(handler=cmd_tests_run)

    tests_run_all = tests_sub.add_parser(
        "run-all", help="Exécuter toute la suite de tests"
    )
    tests_run_all.add_argument(
        "-v", "--verbose", action="store_true", help="Sortie détaillée"
    )
    tests_run_all.set_defaults(handler=cmd_tests_run)

    # --- pipeline vision orchestré (flux Prefect) ---------------------
    pipeline_parser = subparsers.add_parser(
        "pipeline",
        help="Orchestrer le pipeline vision (flux Prefect ou mode local)",
    )
    pipeline_sub = pipeline_parser.add_subparsers(
        dest="pipeline_command", required=True
    )
    pipeline_run = pipeline_sub.add_parser(
        "run",
        help=(
            "Exécuter validation, anomalies, groupes, manifeste, audit et "
            "revue ; construire le dataset uniquement si une cible est fournie"
        ),
    )
    pipeline_target = pipeline_run.add_mutually_exclusive_group()
    pipeline_target.add_argument(
        "--version",
        default=None,
        help=(
            "Version de dataset à matérialiser en fin de pipeline (ex. v3) ; "
            "prioritaire sur build_dataset.version"
        ),
    )
    pipeline_target.add_argument(
        "--output",
        default=None,
        help=(
            "Dossier cible explicite du dataset ; prioritaire sur "
            "build_dataset.output"
        ),
    )
    pipeline_run.add_argument(
        "--skip-build",
        action="store_true",
        help="Ne jamais matérialiser de dataset, même si une cible est configurée",
    )
    pipeline_run.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Simuler uniquement la matérialisation finale du dataset "
            "(les autres étapes s'exécutent normalement)"
        ),
    )
    pipeline_run.set_defaults(handler=cmd_pipeline_run)

    # --- expériences YOLO (JSON local + MLflow optionnel) -------------
    experiments_parser = subparsers.add_parser(
        "experiments",
        help="Enregistrer ou lister les expériences YOLO (JSON local + MLflow)",
    )
    experiments_sub = experiments_parser.add_subparsers(
        dest="experiments_command", required=True
    )
    experiments_log = experiments_sub.add_parser(
        "log",
        help=(
            "Enregistrer un dossier de run Ultralytics : métriques, "
            "paramètres, git, dataset/manifeste et artefacts"
        ),
    )
    experiments_log.add_argument(
        "--run-dir",
        required=True,
        help="Dossier d'exécution YOLO (ex. runs/vision/yolo11n_baseline-2)",
    )
    experiments_log.add_argument(
        "--tracking-dir",
        default=None,
        help=(
            "Dossier des enregistrements JSON locaux (défaut params.yaml "
            "experiments.tracking_dir)"
        ),
    )
    experiments_log.add_argument(
        "--mlflow-uri",
        default=None,
        help=(
            "URI MLflow (prioritaire sur experiments.mlflow_tracking_uri et "
            "MLFLOW_TRACKING_URI)"
        ),
    )
    experiments_log.add_argument(
        "--mlflow-experiment",
        default=None,
        help=(
            "Nom de l'expérience MLflow (défaut params.yaml "
            "experiments.mlflow_experiment)"
        ),
    )
    experiments_log.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Écrire uniquement l'enregistrement JSON local, sans MLflow",
    )
    experiments_log.set_defaults(handler=cmd_experiments_log)

    experiments_list = experiments_sub.add_parser(
        "list", help="Lister les expériences enregistrées localement"
    )
    experiments_list.add_argument(
        "--tracking-dir",
        default=None,
        help=(
            "Dossier des enregistrements JSON locaux (défaut params.yaml "
            "experiments.tracking_dir)"
        ),
    )
    experiments_list.set_defaults(handler=cmd_experiments_list)

    # --- entraînement YOLO paramétré (plan / run) ----------------------
    training_parser = subparsers.add_parser(
        "training",
        help=(
            "Planifier ou lancer l'entraînement YOLO depuis params.yaml "
            "(aucun lancement sans --execute)"
        ),
    )
    training_sub = training_parser.add_subparsers(
        dest="training_command", required=True
    )
    training_plan = training_sub.add_parser(
        "plan",
        help="Valider les paramètres et afficher le plan sans entraîner",
    )
    _add_training_arguments(training_plan)
    training_plan.set_defaults(handler=cmd_training_plan)

    training_run = training_sub.add_parser(
        "run",
        help=(
            "Afficher le plan puis entraîner uniquement avec --execute ; "
            "l'expérience est journalisée automatiquement"
        ),
    )
    _add_training_arguments(training_run)
    training_mode = training_run.add_mutually_exclusive_group()
    training_mode.add_argument(
        "--dry-run",
        dest="execute",
        action="store_false",
        help="Afficher le plan sans lancer l'entraînement (défaut)",
    )
    training_mode.add_argument(
        "--execute",
        dest="execute",
        action="store_true",
        help=(
            "Lancer réellement l'entraînement YOLO (GPU/CPU) puis "
            "enregistrer l'expérience"
        ),
    )
    training_run.set_defaults(
        handler=cmd_training_run, execute=False
    )

    # --- évaluation YOLO sur split gelé -------------------------------
    evaluation_parser = subparsers.add_parser(
        "evaluation",
        help=(
            "Planifier ou exécuter l'évaluation YOLO sur un split gelé "
            "(aucune évaluation sans --execute)"
        ),
    )
    evaluation_sub = evaluation_parser.add_subparsers(
        dest="evaluation_command", required=True
    )
    evaluation_plan = evaluation_sub.add_parser(
        "plan",
        help="Valider le modèle et le split puis afficher le plan sans évaluer",
    )
    _add_evaluation_arguments(evaluation_plan)
    evaluation_plan.set_defaults(handler=cmd_evaluation_plan)
    evaluation_run = evaluation_sub.add_parser(
        "run",
        help=(
            "Afficher le plan puis évaluer uniquement avec --execute et "
            "écrire le rapport JSON"
        ),
    )
    _add_evaluation_arguments(evaluation_run)
    evaluation_mode = evaluation_run.add_mutually_exclusive_group()
    evaluation_mode.add_argument(
        "--dry-run",
        dest="execute",
        action="store_false",
        help="Afficher le plan sans lancer l'évaluation (défaut)",
    )
    evaluation_mode.add_argument(
        "--execute",
        dest="execute",
        action="store_true",
        help="Lancer réellement l'évaluation YOLO et écrire le rapport JSON",
    )
    evaluation_run.set_defaults(
        handler=cmd_evaluation_run, execute=False
    )

    # --- inférence YOLO ------------------------------------------------
    inference_parser = subparsers.add_parser(
        "inference",
        help=(
            "Planifier ou exécuter l'inférence YOLO sur une image ou un "
            "dossier (aucune inférence sans --execute)"
        ),
    )
    inference_sub = inference_parser.add_subparsers(
        dest="inference_command", required=True
    )
    inference_plan = inference_sub.add_parser(
        "plan",
        help="Valider le modèle et la source puis afficher le plan sans inférer",
    )
    _add_inference_arguments(inference_plan)
    inference_plan.set_defaults(handler=cmd_inference_plan)
    inference_run = inference_sub.add_parser(
        "run",
        help=(
            "Afficher le plan puis inférer uniquement avec --execute et "
            "écrire predictions.json"
        ),
    )
    _add_inference_arguments(inference_run)
    inference_mode = inference_run.add_mutually_exclusive_group()
    inference_mode.add_argument(
        "--dry-run",
        dest="execute",
        action="store_false",
        help="Afficher le plan sans lancer l'inférence (défaut)",
    )
    inference_mode.add_argument(
        "--execute",
        dest="execute",
        action="store_true",
        help="Lancer réellement l'inférence YOLO et écrire predictions.json",
    )
    inference_run.set_defaults(
        handler=cmd_inference_run, execute=False
    )

    # --- registre local des versions de modèle -------------------------
    models_parser = subparsers.add_parser(
        "models",
        help=(
            "Registre local des versions de modèle YOLO déployées "
            "(déploiement, liste, retour arrière)"
        ),
    )
    models_sub = models_parser.add_subparsers(
        dest="models_command", required=True
    )
    models_list = models_sub.add_parser(
        "list",
        help="Lister les versions déployées, la version active et l'historique",
    )
    models_list.add_argument(
        "--registry-dir",
        default=None,
        help=(
            "Dossier du registre (défaut variable MODEL_REGISTRY_DIR ou "
            "storage/model_registry sous la racine du workspace)"
        ),
    )
    models_list.set_defaults(handler=cmd_models_list)

    models_current = models_sub.add_parser(
        "current", help="Afficher la version active et ses détails"
    )
    models_current.add_argument(
        "--registry-dir",
        default=None,
        help=(
            "Dossier du registre (défaut variable MODEL_REGISTRY_DIR ou "
            "storage/model_registry sous la racine du workspace)"
        ),
    )
    models_current.set_defaults(handler=cmd_models_current)

    models_deploy = models_sub.add_parser(
        "deploy",
        help=(
            "Copier un fichier de poids .pt dans une version immuable du "
            "registre et l'activer"
        ),
    )
    models_deploy.add_argument(
        "weights",
        help=(
            "Fichier de poids .pt à déployer (chemin relatif à la racine du "
            "workspace ou absolu)"
        ),
    )
    models_deploy.add_argument(
        "--name",
        default=None,
        help=(
            "Nom lisible de la version (défaut : <run>/<fichier> ou le nom "
            "du fichier)"
        ),
    )
    models_deploy.add_argument(
        "--notes",
        default=None,
        help="Notes libres associées à la version déployée",
    )
    models_deploy.add_argument(
        "--registry-dir",
        default=None,
        help=(
            "Dossier du registre (défaut variable MODEL_REGISTRY_DIR ou "
            "storage/model_registry sous la racine du workspace)"
        ),
    )
    models_deploy.set_defaults(handler=cmd_models_deploy)

    models_rollback = models_sub.add_parser(
        "rollback",
        help=(
            "Réactiver la version précédente ou une version explicite sans "
            "supprimer les autres versions"
        ),
    )
    models_rollback.add_argument(
        "--to",
        dest="to_version",
        default=None,
        help=(
            "Version cible explicite (ex. v1) ; par défaut la version active "
            "précédente enregistrée dans l'historique"
        ),
    )
    models_rollback.add_argument(
        "--dry-run",
        action="store_true",
        help="Afficher la cible sans modifier le registre",
    )
    models_rollback.add_argument(
        "--registry-dir",
        default=None,
        help=(
            "Dossier du registre (défaut variable MODEL_REGISTRY_DIR ou "
            "storage/model_registry sous la racine du workspace)"
        ),
    )
    models_rollback.set_defaults(handler=cmd_models_rollback)

    # --- métriques locales des tâches ----------------------------------
    metrics_parser = subparsers.add_parser(
        "metrics",
        help=(
            "Métriques locales des tâches (durée, temps CPU, statuts, "
            "taux d'échec)"
        ),
    )
    metrics_sub = metrics_parser.add_subparsers(
        dest="metrics_command", required=True
    )
    metrics_show = metrics_sub.add_parser(
        "show",
        help=(
            "Afficher le résumé agrégé des tâches et les derniers "
            "enregistrements"
        ),
    )
    metrics_show.add_argument(
        "--metrics-dir",
        default=None,
        help=(
            "Dossier des métriques (défaut variable TASK_METRICS_DIR ou "
            "storage/observability sous la racine du workspace)"
        ),
    )
    metrics_show.add_argument(
        "--limit",
        type=int,
        default=10,
        help=(
            "Nombre de derniers enregistrements détaillés (0 à 100, "
            "défaut 10)"
        ),
    )
    metrics_show.set_defaults(handler=cmd_metrics_show)

    # --- déploiements Prefect des flux vision --------------------------
    deployments_parser = subparsers.add_parser(
        "deployments",
        help="Enregistrer les déploiements Prefect des flux vision",
    )
    deployments_sub = deployments_parser.add_subparsers(
        dest="deployments_command", required=True
    )
    deployments_register = deployments_sub.add_parser(
        "register",
        help=(
            "Créer ou mettre à jour les déploiements sur le serveur Prefect "
            "(work pool process par défaut)"
        ),
    )
    deployments_register.add_argument(
        "--work-pool",
        default="default-agent-pool",
        help="Nom du work pool Prefect cible (défaut default-agent-pool)",
    )
    deployments_register.add_argument(
        "--repo-root",
        default=None,
        help=(
            "Racine du dépôt montée dans le worker (défaut dossier de "
            "params.yaml)"
        ),
    )
    deployments_register.add_argument(
        "--dry-run",
        action="store_true",
        help="Afficher les déploiements prévus sans contacter Prefect",
    )
    deployments_register.set_defaults(handler=cmd_deployments_register)

    # --- capteurs (AE / SHM) -------------------------------------------
    sensors_parser = subparsers.add_parser(
        "sensors",
        help=(
            "Pipeline capteurs : préparation du cache AE, exploration et "
            "baseline temporelle"
        ),
    )
    sensors_sub = sensors_parser.add_subparsers(
        dest="sensors_command", required=True
    )
    sensors_prepare = sensors_sub.add_parser(
        "prepare",
        help=(
            "Convertir les tables MATLAB AE Features en cache standardisé "
            "via MATLAB puis valider"
        ),
    )
    sensors_prepare.add_argument(
        "--raw-dir",
        default=None,
        help="Dossier AE Features brut (défaut sensors.ae_features_dir)",
    )
    sensors_prepare.add_argument(
        "--processed-dir",
        default=None,
        help="Dossier traité (défaut sensors.processed_dir)",
    )
    sensors_prepare.add_argument(
        "--matlab",
        default="matlab",
        help="Exécutable MATLAB (défaut matlab dans le PATH)",
    )
    sensors_prepare.add_argument(
        "--dry-run",
        action="store_true",
        help="Afficher le plan sans écrire ni lancer MATLAB",
    )
    sensors_prepare.add_argument(
        "--force",
        action="store_true",
        help="Reconvertir même si le cache AE existe déjà",
    )
    sensors_prepare.set_defaults(handler=cmd_sensors_prepare)

    sensors_explore = sensors_sub.add_parser(
        "explore",
        help="Inventorier les sources capteurs et valider le cache AE et le SHM",
    )
    sensors_explore.add_argument(
        "--output",
        default=None,
        help=(
            "Rapport JSON (défaut "
            "<sensors.reports_dir>/exploration/sensor_exploration.json)"
        ),
    )
    sensors_explore.set_defaults(handler=cmd_sensors_explore)

    sensors_baseline = sensors_sub.add_parser(
        "baseline",
        help="Baseline temporelle AE : classification début/fin de vie",
    )
    sensors_baseline_sub = sensors_baseline.add_subparsers(
        dest="sensors_baseline_command", required=True
    )
    sensors_baseline_plan = sensors_baseline_sub.add_parser(
        "plan",
        help="Afficher le plan de la baseline sans entraîner",
    )
    sensors_baseline_plan.add_argument(
        "--name",
        default=None,
        help="Nom du rapport (défaut sensors.baseline.name)",
    )
    sensors_baseline_plan.add_argument(
        "--output",
        default=None,
        help="Chemin du rapport JSON (défaut <reports_dir>/baseline/<name>.json)",
    )
    sensors_baseline_plan.set_defaults(handler=cmd_sensors_baseline_plan)

    sensors_baseline_run = sensors_baseline_sub.add_parser(
        "run",
        help=(
            "Afficher le plan puis entraîner/évaluer la baseline uniquement "
            "avec --execute"
        ),
    )
    sensors_baseline_run.add_argument(
        "--name",
        default=None,
        help="Nom du rapport (défaut sensors.baseline.name)",
    )
    sensors_baseline_run.add_argument(
        "--output",
        default=None,
        help="Chemin du rapport JSON (défaut <reports_dir>/baseline/<name>.json)",
    )
    sensors_baseline_run.add_argument(
        "--overwrite",
        action="store_true",
        help="Remplacer un rapport JSON existant",
    )
    sensors_baseline_run.add_argument(
        "--tracking-dir",
        default=None,
        help="Dossier du suivi JSON local (défaut sensors.tracking_dir)",
    )
    sensors_baseline_run.add_argument(
        "--mlflow-uri",
        default=None,
        help="URI MLflow (défaut sensors.mlflow_tracking_uri ou MLFLOW_TRACKING_URI)",
    )
    sensors_baseline_run.add_argument(
        "--mlflow-experiment",
        default=None,
        help="Nom d'expérience MLflow (défaut sensors.mlflow_experiment)",
    )
    sensors_baseline_run.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Désactiver l'envoi MLflow (suivi JSON local uniquement)",
    )
    sensors_baseline_mode = sensors_baseline_run.add_mutually_exclusive_group()
    sensors_baseline_mode.add_argument(
        "--dry-run",
        dest="execute",
        action="store_false",
        help="Afficher le plan sans entraîner (défaut)",
    )
    sensors_baseline_mode.add_argument(
        "--execute",
        dest="execute",
        action="store_true",
        help="Entraîner et évaluer la baseline puis écrire le rapport JSON",
    )
    sensors_baseline_run.set_defaults(
        handler=cmd_sensors_baseline_run, execute=False
    )

    sensors_sequence = sensors_sub.add_parser(
        "sequence",
        help="Modèles séquentiels AE (CNN 1D ou GRU) : plan et exécution",
    )
    sensors_sequence_sub = sensors_sequence.add_subparsers(
        dest="sensors_sequence_command", required=True
    )
    sensors_sequence_plan = sensors_sequence_sub.add_parser(
        "plan",
        help="Afficher le plan d'entraînement séquentiel sans entraîner",
    )
    sensors_sequence_plan.add_argument(
        "--name",
        default=None,
        help="Nom du rapport (défaut sensors.sequence.name)",
    )
    sensors_sequence_plan.add_argument(
        "--architecture",
        choices=("cnn1d", "gru"),
        default=None,
        help="Architecture (défaut sensors.sequence.architecture)",
    )
    sensors_sequence_plan.add_argument(
        "--device",
        choices=("cpu", "auto", "cuda"),
        default=None,
        help="Device PyTorch (défaut sensors.sequence.device)",
    )
    sensors_sequence_plan.add_argument(
        "--output",
        default=None,
        help="Chemin du rapport JSON (défaut <reports_dir>/sequence/<name>.json)",
    )
    sensors_sequence_plan.set_defaults(handler=cmd_sensors_sequence_plan)

    sensors_sequence_run = sensors_sequence_sub.add_parser(
        "run",
        help=(
            "Afficher le plan puis entraîner/évaluer le modèle séquentiel "
            "uniquement avec --execute"
        ),
    )
    sensors_sequence_run.add_argument(
        "--name",
        default=None,
        help="Nom du rapport (défaut sensors.sequence.name)",
    )
    sensors_sequence_run.add_argument(
        "--architecture",
        choices=("cnn1d", "gru"),
        default=None,
        help="Architecture (défaut sensors.sequence.architecture)",
    )
    sensors_sequence_run.add_argument(
        "--device",
        choices=("cpu", "auto", "cuda"),
        default=None,
        help="Device PyTorch (défaut sensors.sequence.device)",
    )
    sensors_sequence_run.add_argument(
        "--output",
        default=None,
        help="Chemin du rapport JSON (défaut <reports_dir>/sequence/<name>.json)",
    )
    sensors_sequence_run.add_argument(
        "--overwrite",
        action="store_true",
        help="Remplacer un rapport JSON existant",
    )
    sensors_sequence_run.add_argument(
        "--tracking-dir",
        default=None,
        help="Dossier du suivi JSON local (défaut sensors.tracking_dir)",
    )
    sensors_sequence_run.add_argument(
        "--mlflow-uri",
        default=None,
        help="URI MLflow (défaut sensors.mlflow_tracking_uri ou MLFLOW_TRACKING_URI)",
    )
    sensors_sequence_run.add_argument(
        "--mlflow-experiment",
        default=None,
        help="Nom d'expérience MLflow (défaut sensors.mlflow_experiment)",
    )
    sensors_sequence_run.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Désactiver l'envoi MLflow (suivi JSON local uniquement)",
    )
    sensors_sequence_mode = sensors_sequence_run.add_mutually_exclusive_group()
    sensors_sequence_mode.add_argument(
        "--dry-run",
        dest="execute",
        action="store_false",
        help="Afficher le plan sans entraîner (défaut)",
    )
    sensors_sequence_mode.add_argument(
        "--execute",
        dest="execute",
        action="store_true",
        help="Entraîner et évaluer le modèle séquentiel puis écrire le rapport JSON",
    )
    sensors_sequence_run.set_defaults(
        handler=cmd_sensors_sequence_run, execute=False
    )

    # --- paramètres ----------------------------------------------------
    params_parser = subparsers.add_parser(
        "params",
        help="Afficher ou valider les paramètres params.yaml",
    )
    params_sub = params_parser.add_subparsers(
        dest="params_command", required=True
    )
    params_show = params_sub.add_parser(
        "show", help="Afficher les paramètres effectifs (chemins résolus)"
    )
    params_show.set_defaults(handler=cmd_params_show)
    params_check = params_sub.add_parser(
        "check", help="Valider le fichier de paramètres"
    )
    params_check.set_defaults(handler=cmd_params_check)

    # --- catalogue des labels de commandes ----------------------------
    labels_parser = subparsers.add_parser(
        "labels",
        help=(
            "Lister les labels, rôles et services Docker Compose des "
            "commandes main.py"
        ),
    )
    labels_parser.add_argument(
        "--label",
        default=None,
        help="Filtrer par label (ex. entrainement, mlflow, pipeline)",
    )
    labels_parser.add_argument(
        "--service",
        default=None,
        help=(
            "Filtrer par service Docker Compose (ex. mlflow, prefect-server, "
            "prefect-worker, local)"
        ),
    )
    labels_parser.set_defaults(handler=cmd_labels)

    # --- commandes pipeline directement accessibles -------------------
    for name, (description, add_arguments, handler) in BUILTIN_SPECS.items():
        builtin_parser = subparsers.add_parser(name, help=description)
        add_arguments(builtin_parser, effective)
        builtin_parser.set_defaults(handler=handler)

    return parser


def _command_task_name(args: argparse.Namespace) -> str:
    parts = [str(getattr(args, "command", "") or "inconnu")]
    for key in sorted(vars(args)):
        if not key.endswith("_command"):
            continue
        value = getattr(args, key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    return "cli:" + " ".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        params_override, cleaned_argv = _extract_params_option(argv)
        params = load_params(
            Path(params_override).expanduser()
            if params_override
            else DEFAULT_PARAMS
        )
    except (ParamsError, OSError) as exc:
        print(f"ERREUR : {exc}")
        return 2
    parser = build_parser(params)
    if not cleaned_argv:
        parser.print_help()
        return 0
    try:
        args = parser.parse_args(cleaned_argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    args._params = params
    command = str(getattr(args, "command", "") or "")
    record_metrics = bool(command) and command != "metrics"
    started = time.perf_counter()
    cpu_started = time.process_time()
    status = "ok"
    exit_code = 0
    error_text: str | None = None
    try:
        result = int(args.handler(args))
        exit_code = result
        if result != 0:
            status = "failed"
        return result
    except KeyboardInterrupt:
        status = "failed"
        exit_code = 130
        error_text = "KeyboardInterrupt"
        print("\nInterrompu par l'utilisateur.")
        return 130
    except BaseException as exc:
        status = "error"
        exit_code = 1
        error_text = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if record_metrics:
            metadata: dict[str, object] = {}
            if hasattr(args, "dry_run"):
                metadata["dry_run"] = bool(getattr(args, "dry_run"))
            if hasattr(args, "execute"):
                metadata["execute"] = bool(getattr(args, "execute"))
            try:
                record_task_run(
                    _command_task_name(args),
                    status,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    cpu_ms=(time.process_time() - cpu_started) * 1000,
                    exit_code=exit_code,
                    error=error_text,
                    metadata=metadata,
                    root=params.base_dir,
                )
            except (TaskMetricsError, OSError) as exc:
                print(
                    f"AVERTISSEMENT : métriques non enregistrées : {exc}",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    raise SystemExit(main())
