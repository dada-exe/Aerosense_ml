"""File de revue des annotations et journal de correction human-in-the-loop.

Le module rassemble en un seul tableau :

- les erreurs et avertissements structurels (``annotation_validator``) ;
- les anomalies geometriques (``anomaly_detector``) ;
- quelques signaux semantiques (label vide, annotations divergentes dans un
  groupe physique/observation issu du manifeste).

Il ne modifie jamais un fichier label ni une image. Les corrections humaines
sont tracees dans un journal CSV separe, cree avec son en-tete s'il n'existe
pas et preserve octet pour octet sinon.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from .annotation_validator import AnnotationValidator
from .anomaly_detector import AnnotationAnomalyDetector
from .grouping import DEFAULT_SPLITS, IMAGE_EXTENSIONS, CLASS_NAMES
from .split_builder import SPLIT_NAMES, read_manifest

REVIEW_QUEUE_COLUMNS = (
    "review_id",
    "category",
    "issue_type",
    "priority",
    "split",
    "image",
    "group_id",
    "box_id",
    "class_name",
    "source",
    "details",
    "status",
)

CORRECTION_LOG_COLUMNS = (
    "correction_id",
    "image",
    "group_id",
    "split",
    "label_path",
    "issue_codes",
    "action",
    "old_value",
    "new_value",
    "reason",
    "reviewed_by",
    "reviewed_at",
    "status",
)

PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}

GEOMETRIC_PRIORITIES = {
    "possible_duplicate": "high",
    "high_overlap": "high",
    "very_small_area": "medium",
    "very_small_dimension": "medium",
    "extreme_aspect_ratio": "medium",
}

DETECTOR_THRESHOLD_KEYS = (
    "min_area_ratio",
    "min_side_px",
    "max_aspect_ratio",
    "overlap_threshold",
    "duplicate_threshold",
)


class AnnotationReviewError(Exception):
    """Erreur de chargement ou de format du journal de correction."""


@dataclass(frozen=True)
class ImageCounts:
    name: str
    stem: str
    split: str
    label_path: Path
    crack_count: int
    dent_count: int
    has_label_content: bool = False

    @property
    def annotation_count(self) -> int:
        return self.crack_count + self.dent_count

    @property
    def is_effectively_empty(self) -> bool:
        """Label vide ou ne contenant que des lignes inexploitables."""
        return self.annotation_count == 0 and not self.has_label_content


@dataclass(frozen=True)
class ReviewEntry:
    category: str
    issue_type: str
    priority: str
    split: str
    image: str
    group_id: str
    box_id: str
    class_name: str
    source: str
    details: str
    status: str = "open"


@dataclass
class AnnotationReviewResult:
    dataset_path: Path
    manifest_path: Path | None
    corrections_path: Path
    entries: list[ReviewEntry]
    stats: dict[str, object]
    parameters: dict[str, object]
    input_sha256: dict[str, str]
    warnings: list[str] = field(default_factory=list)
    correction_log_action: str = "existing"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_image_counts(dataset_root: Path) -> tuple[dict[str, ImageCounts], dict[str, dict[str, str]], list[str]]:
    """Charge les compteurs par image de facon tolerante aux labels invalides."""
    images: dict[str, ImageCounts] = {}
    names_by_split_stem: dict[str, dict[str, str]] = defaultdict(dict)
    warnings: list[str] = []

    for split in DEFAULT_SPLITS:
        image_dir = dataset_root / split / "images"
        label_dir = dataset_root / split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(
                f"Dossiers images/labels introuvables pour {split} : {dataset_root}"
            )
        for image_path in sorted(image_dir.iterdir(), key=lambda p: p.name.lower()):
            if not image_path.is_file():
                continue
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            cracks = 0
            dents = 0
            has_label_content = False
            if label_path.is_file():
                for line in label_path.read_text(encoding="utf-8-sig").splitlines():
                    if line.strip():
                        has_label_content = True
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    try:
                        class_id = int(float(parts[0]))
                        float(parts[1])
                        float(parts[2])
                        float(parts[3])
                        float(parts[4])
                    except ValueError:
                        continue
                    if class_id == 0:
                        cracks += 1
                    elif class_id == 1:
                        dents += 1
            if image_path.name in images:
                warnings.append(
                    f"Nom d'image duplique entre splits : {image_path.name} "
                    f"({images[image_path.name].split} et {split})"
                )
                continue
            images[image_path.name] = ImageCounts(
                name=image_path.name,
                stem=image_path.stem,
                split=split,
                label_path=label_path,
                crack_count=cracks,
                dent_count=dents,
                has_label_content=has_label_content,
            )
            names_by_split_stem[split][image_path.stem] = image_path.name
    return images, names_by_split_stem, warnings


def _ensure_correction_log(path: Path) -> str:
    if path.is_file():
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
        missing = [column for column in CORRECTION_LOG_COLUMNS if column not in header]
        if missing:
            raise AnnotationReviewError(
                f"Journal de correction invalide ({path}) : colonnes manquantes "
                + ", ".join(missing)
            )
        return "existing"

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CORRECTION_LOG_COLUMNS)
    return "created"


def build_annotation_review(
    dataset_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    corrections_path: str | Path,
    ensure_correction_log: bool = True,
    detector_thresholds: Mapping[str, float] | None = None,
) -> AnnotationReviewResult:
    dataset_root = Path(dataset_path).resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset introuvable : {dataset_root}")

    thresholds: dict[str, float] = {}
    if detector_thresholds is not None:
        unknown = sorted(
            set(detector_thresholds) - set(DETECTOR_THRESHOLD_KEYS)
        )
        if unknown:
            raise ValueError(
                "Seuils de détecteur inconnus : " + ", ".join(unknown)
            )
        thresholds = {
            key: float(detector_thresholds[key])
            for key in DETECTOR_THRESHOLD_KEYS
            if key in detector_thresholds
        }

    manifest_file = Path(manifest_path).resolve() if manifest_path else None
    if manifest_file is not None and not manifest_file.is_file():
        raise FileNotFoundError(f"Manifeste introuvable : {manifest_file}")

    corrections = Path(corrections_path).resolve()
    input_sha256: dict[str, str] = {}
    data_yaml = dataset_root / "data.yaml"
    if data_yaml.is_file():
        input_sha256["data.yaml"] = _sha256_file(data_yaml)

    images, names_by_split_stem, warnings = _load_image_counts(dataset_root)
    entries: list[ReviewEntry] = []

    # 1. Erreurs et avertissements structurels.
    validator = AnnotationValidator(dataset_root)
    for report in validator.validate_dataset():
        for issue in report.issues:
            file_name = issue.file
            stem = Path(file_name).stem if file_name else ""
            image_name = names_by_split_stem.get(report.split, {}).get(stem, file_name)
            location = f" (ligne {issue.line})" if issue.line else ""
            entries.append(
                ReviewEntry(
                    category="structural",
                    issue_type=f"structural_{issue.code}",
                    priority="high" if issue.severity == "error" else "medium",
                    split=report.split,
                    image=image_name,
                    group_id="",
                    box_id="",
                    class_name="",
                    source="annotation_validator",
                    details=f"{issue.message}{location}",
                )
            )

    # 2. Anomalies geometriques.
    detector = AnnotationAnomalyDetector(dataset_root, **thresholds)
    anomalies = list(detector.analyze_dataset())
    for anomaly in anomalies:
        image_name = names_by_split_stem.get(anomaly.split, {}).get(
            anomaly.image, anomaly.image
        )
        entries.append(
            ReviewEntry(
                category="geometric",
                issue_type=anomaly.anomaly_type,
                priority=GEOMETRIC_PRIORITIES.get(anomaly.anomaly_type, "medium"),
                split=anomaly.split,
                image=image_name,
                group_id="",
                box_id=anomaly.box_id,
                class_name=anomaly.class_name,
                source="anomaly_detector",
                details=(
                    f"valeur={anomaly.value} seuil={anomaly.threshold} ; "
                    f"{anomaly.recommendation}"
                ),
            )
        )

    # 3. Signaux semantiques : labels vides (un label invalide est deja
    # signale par le validateur structurel et n'est pas compte deux fois).
    for image_name in sorted(images, key=str.lower):
        info = images[image_name]
        if info.is_effectively_empty:
            entries.append(
                ReviewEntry(
                    category="semantic",
                    issue_type="empty_label",
                    priority="high",
                    split=info.split,
                    image=image_name,
                    group_id="",
                    box_id="",
                    class_name="",
                    source="annotation_review",
                    details=(
                        "Label vide : vérifier qu'aucun dommage n'est présent "
                        "ou que l'annotation n'a pas été oubliée."
                    ),
                )
            )

    # 4. Signaux semantiques : divergence dans un groupe physique/observation.
    if manifest_file is not None:
        input_sha256[manifest_file.name] = _sha256_file(manifest_file)
        rows = read_manifest(manifest_file)
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            groups[row.get("group_id", "")].append(row)
        for group_id in sorted(groups):
            group_rows = groups[group_id]
            if not group_id or len(group_rows) < 2:
                continue
            has_physical_identity = any(
                row.get("physical_group_ids", "").strip()
                or row.get("observation_ids", "").strip()
                for row in group_rows
            )
            if not has_physical_identity:
                continue
            combos: Counter[tuple[int, int]] = Counter()
            for row in group_rows:
                name = row.get("image", "")
                info = images.get(name)
                if info is not None:
                    combos[(info.crack_count, info.dent_count)] += 1
                else:
                    try:
                        combos[
                            (int(row.get("crack_count", 0) or 0), int(row.get("dent_count", 0) or 0))
                        ] += 1
                    except ValueError:
                        combos[(0, 0)] += 1
            if len(combos) > 1:
                split_values = sorted(
                    {
                        row.get("new_split", "")
                        for row in group_rows
                        if row.get("new_split", "")
                    }
                )
                combo_text = ", ".join(
                    f"{crack}c/{dent}d x{count}"
                    for (crack, dent), count in sorted(combos.items())
                )
                entries.append(
                    ReviewEntry(
                        category="semantic",
                        issue_type="physical_group_annotation_mismatch",
                        priority="medium",
                        split=";".join(split_values),
                        image="",
                        group_id=group_id,
                        box_id="",
                        class_name="",
                        source="split_manifest",
                        details=(
                            f"{len(group_rows)} images dans le groupe {group_id} ; "
                            f"combinaisons (crack,dent) différentes : {combo_text}."
                        ),
                    )
                )

    if ensure_correction_log:
        action = _ensure_correction_log(corrections)
    else:
        action = "checked" if corrections.is_file() else "absent"

    entries.sort(
        key=lambda entry: (
            PRIORITY_ORDER.get(entry.priority, 99),
            entry.category,
            entry.split,
            entry.image,
            entry.group_id,
            entry.box_id,
            entry.issue_type,
            entry.details,
        )
    )

    stats = {
        "total_items": len(entries),
        "by_category": dict(sorted(Counter(e.category for e in entries).items())),
        "by_priority": dict(sorted(Counter(e.priority for e in entries).items())),
        "by_issue_type": dict(sorted(Counter(e.issue_type for e in entries).items())),
        "by_split": dict(sorted(Counter(e.split for e in entries).items())),
        "images_scanned": len(images),
        "geometric_anomalies": len(anomalies),
        "empty_labels": sum(
            1 for info in images.values() if info.is_effectively_empty
        ),
    }
    parameters = {
        "schema_version": "1.0",
        "dataset": dataset_root.as_posix(),
        "manifest": manifest_file.as_posix() if manifest_file else None,
        "corrections_log": corrections.as_posix(),
        "correction_log_action": action,
        "geometric_priorities": dict(GEOMETRIC_PRIORITIES),
        "detector_thresholds": thresholds,
    }
    return AnnotationReviewResult(
        dataset_path=dataset_root,
        manifest_path=manifest_file,
        corrections_path=corrections,
        entries=entries,
        stats=stats,
        parameters=parameters,
        input_sha256=dict(sorted(input_sha256.items())),
        warnings=warnings,
        correction_log_action=action,
    )


def summarize_review(result: AnnotationReviewResult) -> str:
    lines = [
        "=" * 68,
        "REVUE DES ANNOTATIONS - AEROSENSE ML",
        "=" * 68,
        f"Dataset          : {result.dataset_path}",
        f"Manifeste        : {result.manifest_path}",
        f"Journal correction: {result.corrections_path} "
        f"({result.correction_log_action})",
        f"Images analysées : {result.stats['images_scanned']}",
        f"Éléments en revue: {result.stats['total_items']}",
        "",
        "Par catégorie :",
    ]
    for name, count in result.stats["by_category"].items():  # type: ignore[union-attr]
        lines.append(f"  {name:15s}: {count}")
    lines.append("")
    lines.append("Par priorité :")
    for name in ("high", "medium", "low"):
        count = result.stats["by_priority"].get(name, 0)  # type: ignore[union-attr]
        lines.append(f"  {name:15s}: {count}")
    lines.append("")
    lines.append("Par type :")
    for name, count in result.stats["by_issue_type"].items():  # type: ignore[union-attr]
        lines.append(f"  {name:35s}: {count}")
    lines.append("")
    lines.append("Par split :")
    for name, count in result.stats["by_split"].items():  # type: ignore[union-attr]
        lines.append(f"  {name:10s}: {count}")
    if result.warnings:
        lines.append("")
        lines.append(f"Avertissements ({len(result.warnings)}) :")
        for warning in result.warnings:
            lines.append(f"  [AVERTISSEMENT] {warning}")
    return "\n".join(lines)


def export_review_reports(
    result: AnnotationReviewResult,
    output_dir: str | Path,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    queue_path = output_dir / "annotation_review_queue.csv"
    with queue_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(REVIEW_QUEUE_COLUMNS))
        writer.writeheader()
        for index, entry in enumerate(result.entries, start=1):
            writer.writerow(
                {
                    "review_id": f"review_{index:05d}",
                    "category": entry.category,
                    "issue_type": entry.issue_type,
                    "priority": entry.priority,
                    "split": entry.split,
                    "image": entry.image,
                    "group_id": entry.group_id,
                    "box_id": entry.box_id,
                    "class_name": entry.class_name,
                    "source": entry.source,
                    "details": entry.details,
                    "status": entry.status,
                }
            )

    summary_path = output_dir / "annotation_review_summary.json"
    payload = {
        "schema_version": "1.0",
        "parameters": result.parameters,
        "input_sha256": result.input_sha256,
        "stats": result.stats,
        "warnings": list(result.warnings),
        "correction_log": {
            "path": result.corrections_path.as_posix(),
            "action": result.correction_log_action,
            "columns": list(CORRECTION_LOG_COLUMNS),
        },
    }
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {"queue": queue_path, "summary": summary_path}
