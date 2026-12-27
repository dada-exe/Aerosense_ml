"""Audit d'un manifeste de split vision avant toute reconstruction de dataset.

Le module verifie :

- la couverture complete et l'unicite des images du manifeste ;
- la coherence des chemins ``image_path`` / ``label_path`` avec le dataset ;
- l'absence de groupe / groupe physique / observation a cheval sur splits ;
- la coherence du resume JSON (SHA-256 du manifeste et statistiques) ;
- les distributions d'images, groupes, classes et tailles de boites par
  split source et par split candidat ;
- les transitions source -> candidat (images et groupes deplaces).

Il ne modifie aucune donnee du dataset audite.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from PIL import Image

from .grouping import CLASS_NAMES, DatasetImage, load_dataset_inventory
from .split_builder import (
    SPLIT_NAMES,
    ManifestValidationReport,
    read_manifest,
    validate_manifest,
)

DEFAULT_TARGET_RATIOS = {"train": 0.70, "valid": 0.15, "test": 0.15}

DISTRIBUTION_COLUMNS = (
    "scheme",
    "split",
    "images",
    "groups",
    "multi_image_groups",
    "singleton_groups",
    "max_group_size",
    "physical_groups",
    "observations",
    "cracks",
    "dents",
    "annotations",
    "images_with_cracks",
    "images_with_dents",
    "empty_labels",
    "target_ratio",
    "image_share",
    "group_share",
    "annotation_share",
    "bbox_area_ratio_p10",
    "bbox_area_ratio_p50",
    "bbox_area_ratio_p90",
    "bbox_width_px_p50",
    "bbox_height_px_p50",
    "bbox_min_side_px_p10",
    "bbox_aspect_ratio_p90",
    "small_area_boxes",
    "small_dimension_boxes",
    "extreme_aspect_boxes",
)

TRANSITION_COLUMNS = (
    "group_id",
    "new_split",
    "source_splits",
    "images",
    "stayed",
    "physical_group_ids",
    "observation_ids",
    "methods",
)

DEFAULT_THRESHOLDS = {
    "min_area_ratio": 0.001,
    "min_side_px": 16.0,
    "max_aspect_ratio": 8.0,
}


class DatasetAuditError(Exception):
    """Erreur de chargement empechant l'audit."""


@dataclass(frozen=True)
class BoundingBoxStat:
    image: str
    split: str
    class_id: int
    class_name: str
    x_center: float
    y_center: float
    width: float
    height: float
    width_px: float
    height_px: float
    area_ratio: float
    aspect_ratio: float

    @property
    def min_side_px(self) -> float:
        return min(self.width_px, self.height_px)


@dataclass
class DatasetAuditResult:
    dataset_path: Path
    manifest_path: Path
    summary_path: Path | None
    parameters: dict[str, object]
    input_sha256: dict[str, str]
    validation: ManifestValidationReport
    integrity_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, object] = field(default_factory=dict)
    summary_check: dict[str, object] = field(default_factory=dict)
    group_transitions: list[dict[str, object]] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return (
            self.validation.is_valid
            and not self.integrity_errors
            and bool(self.summary_check.get("is_consistent", True))
        )


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _percentile(values: Sequence[float], quantile: float) -> float:
    """Percentile lineaire deterministe (0 <= quantile <= 1)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction)


def _round(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _load_boxes(
    images: Mapping[str, DatasetImage],
) -> tuple[list[BoundingBoxStat], list[str]]:
    boxes: list[BoundingBoxStat] = []
    warnings: list[str] = []

    for image_name in sorted(images, key=str.lower):
        image = images[image_name]
        try:
            with Image.open(image.image_path) as pil_image:
                image_width, image_height = pil_image.size
        except OSError as exc:
            warnings.append(
                f"Dimensions illisibles pour {image_name} : {exc}"
            )
            continue

        for line_number, line in enumerate(
            image.label_path.read_text(encoding="utf-8-sig").splitlines(),
            start=1,
        ):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                warnings.append(
                    f"Annotation ignoree (format) : {image.label_path}:{line_number}"
                )
                continue
            try:
                class_id = int(float(parts[0]))
                x_center, y_center, width, height = (
                    float(parts[index]) for index in range(1, 5)
                )
            except ValueError:
                warnings.append(
                    f"Annotation ignoree (valeurs) : {image.label_path}:{line_number}"
                )
                continue
            if class_id not in CLASS_NAMES or width <= 0 or height <= 0:
                warnings.append(
                    f"Annotation ignoree (classe/dimensions) : "
                    f"{image.label_path}:{line_number}"
                )
                continue

            width_px = width * image_width
            height_px = height * image_height
            boxes.append(
                BoundingBoxStat(
                    image=image_name,
                    split=image.split,
                    class_id=class_id,
                    class_name=CLASS_NAMES[class_id],
                    x_center=x_center,
                    y_center=y_center,
                    width=width,
                    height=height,
                    width_px=width_px,
                    height_px=height_px,
                    area_ratio=width * height,
                    aspect_ratio=max(width / height, height / width),
                )
            )

    return boxes, warnings


def _aggregate_split(
    images: Sequence[DatasetImage],
    boxes: Sequence[BoundingBoxStat],
    split_groups: Sequence[str],
    physical_groups: Sequence[str],
    observations: Sequence[str],
    *,
    target_ratio: float = 0.0,
) -> dict[str, object]:
    group_sizes = Counter(split_groups)
    annotations = sum(image.crack_count + image.dent_count for image in images)
    cracks = sum(image.crack_count for image in images)
    dents = sum(image.dent_count for image in images)

    areas = [box.area_ratio for box in boxes]
    widths_px = [box.width_px for box in boxes]
    heights_px = [box.height_px for box in boxes]
    min_sides = [box.min_side_px for box in boxes]
    aspects = [box.aspect_ratio for box in boxes]

    return {
        "images": len(images),
        "groups": len(group_sizes),
        "multi_image_groups": sum(1 for size in group_sizes.values() if size > 1),
        "singleton_groups": sum(1 for size in group_sizes.values() if size == 1),
        "max_group_size": max(group_sizes.values(), default=0),
        "physical_groups": len(set(physical_groups)),
        "observations": len(set(observations)),
        "cracks": cracks,
        "dents": dents,
        "annotations": annotations,
        "images_with_cracks": sum(1 for image in images if image.crack_count > 0),
        "images_with_dents": sum(1 for image in images if image.dent_count > 0),
        "empty_labels": sum(
            1 for image in images if image.crack_count + image.dent_count == 0
        ),
        "target_ratio": _round(target_ratio, 6),
        "image_share": 0.0,
        "group_share": 0.0,
        "annotation_share": 0.0,
        "bbox_area_ratio_p10": _round(_percentile(areas, 0.10)),
        "bbox_area_ratio_p50": _round(_percentile(areas, 0.50)),
        "bbox_area_ratio_p90": _round(_percentile(areas, 0.90)),
        "bbox_width_px_p50": _round(_percentile(widths_px, 0.50)),
        "bbox_height_px_p50": _round(_percentile(heights_px, 0.50)),
        "bbox_min_side_px_p10": _round(_percentile(min_sides, 0.10)),
        "bbox_aspect_ratio_p90": _round(_percentile(aspects, 0.90)),
        "small_area_boxes": sum(
            1 for box in boxes if box.area_ratio < DEFAULT_THRESHOLDS["min_area_ratio"]
        ),
        "small_dimension_boxes": sum(
            1
            for box in boxes
            if min(box.width_px, box.height_px) < DEFAULT_THRESHOLDS["min_side_px"]
        ),
        "extreme_aspect_boxes": sum(
            1
            for box in boxes
            if box.aspect_ratio > DEFAULT_THRESHOLDS["max_aspect_ratio"]
        ),
    }


def _fill_shares(
    stats_by_split: Mapping[str, dict[str, object]],
    totals: Mapping[str, int],
) -> None:
    for split_stats in stats_by_split.values():
        for metric, share_key in (
            ("images", "image_share"),
            ("groups", "group_share"),
            ("annotations", "annotation_share"),
        ):
            total = int(totals[metric])
            split_stats[share_key] = (
                _round(int(split_stats[metric]) / total) if total > 0 else 0.0
            )


def _as_int(value: object) -> int:
    return int(value)  # type: ignore[arg-type]


def _check_summary(
    summary_path: Path | None,
    manifest_sha256: str,
    manifest_rows: Sequence[Mapping[str, str]],
) -> tuple[dict[str, object], list[str]]:
    if summary_path is None:
        return {"checked": False, "is_consistent": True}, []
    if not summary_path.is_file():
        raise FileNotFoundError(f"Resume introuvable : {summary_path}")

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    recorded_sha = payload.get("manifest_sha256")
    if recorded_sha != manifest_sha256:
        errors.append(
            "SHA-256 du resume different du manifeste : "
            f"{recorded_sha!r} != {manifest_sha256!r}."
        )

    per_split_rows: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in manifest_rows:
        per_split_rows[row.get("new_split", "")].append(row)

    summary_stats = payload.get("stats")
    if isinstance(summary_stats, dict):
        totals = summary_stats.get("totals")
        if isinstance(totals, dict):
            expected_images = len(manifest_rows)
            expected_groups = len({row.get("group_id", "") for row in manifest_rows})
            if _as_int(totals.get("images", -1)) != expected_images:
                errors.append(
                    "Resume incoherent : total images "
                    f"{totals.get('images')} != {expected_images}."
                )
            if _as_int(totals.get("groups", -1)) != expected_groups:
                errors.append(
                    "Resume incoherent : total groupes "
                    f"{totals.get('groups')} != {expected_groups}."
                )

        per_split = summary_stats.get("per_split")
        if isinstance(per_split, dict):
            for split in SPLIT_NAMES:
                values = per_split.get(split)
                if not isinstance(values, dict):
                    errors.append(
                        f"Resume incoherent : split {split!r} absent des statistiques."
                    )
                    continue
                rows = per_split_rows.get(split, [])
                expected = {
                    "images": len(rows),
                    "groups": len({row.get("group_id", "") for row in rows}),
                    "cracks": sum(int(row.get("crack_count", 0) or 0) for row in rows),
                    "dents": sum(int(row.get("dent_count", 0) or 0) for row in rows),
                }
                for key, expected_value in expected.items():
                    if _as_int(values.get(key, -1)) != expected_value:
                        errors.append(
                            f"Resume incoherent : {split}.{key} "
                            f"{values.get(key)} != {expected_value}."
                        )
    else:
        errors.append("Resume incoherent : bloc 'stats' absent.")

    return (
        {
            "checked": True,
            "path": summary_path.as_posix(),
            "is_consistent": not errors,
            "recorded_manifest_sha256": recorded_sha,
            "computed_manifest_sha256": manifest_sha256,
            "errors": errors,
        },
        errors,
    )


def audit_dataset(
    dataset_path: str | Path,
    manifest_path: str | Path,
    *,
    summary_path: str | Path | None = None,
    target_ratios: Mapping[str, float] = DEFAULT_TARGET_RATIOS,
    auto_detect_summary: bool = True,
) -> DatasetAuditResult:
    """Audite un manifeste sans modifier le dataset ni le manifeste."""
    dataset_root = Path(dataset_path).resolve()
    manifest_file = Path(manifest_path).resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset introuvable : {dataset_root}")
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Manifeste introuvable : {manifest_file}")

    normalized_ratios = {str(key): float(value) for key, value in target_ratios.items()}
    if set(normalized_ratios) != set(SPLIT_NAMES):
        raise ValueError(
            f"Les ratios cibles doivent porter sur {SPLIT_NAMES}, "
            f"recu : {sorted(normalized_ratios)}"
        )
    if any(value <= 0 for value in normalized_ratios.values()):
        raise ValueError("Chaque ratio cible doit être strictement positif.")
    if abs(sum(normalized_ratios.values()) - 1.0) > 1e-6:
        raise ValueError("La somme des ratios cibles doit valoir 1.0.")

    inventory_root, images = load_dataset_inventory(dataset_root)
    rows = read_manifest(manifest_file)
    validation = validate_manifest(rows, known_images=images.keys())

    integrity_errors: list[str] = []
    warnings: list[str] = []
    input_sha256: dict[str, str] = {
        manifest_file.name: _sha256_file(manifest_file),
    }
    manifest_payload = manifest_file.read_bytes()
    manifest_sha256 = _sha256_bytes(manifest_payload)

    data_yaml = inventory_root / "data.yaml"
    if data_yaml.is_file():
        input_sha256["data.yaml"] = _sha256_file(data_yaml)

    # Resolution du resume JSON : explicite, ou fichier frere automatique.
    resolved_summary: Path | None = None
    if summary_path is not None:
        resolved_summary = Path(summary_path).resolve()
        if not resolved_summary.is_file():
            raise FileNotFoundError(f"Resume introuvable : {resolved_summary}")
    elif auto_detect_summary:
        candidate = manifest_file.with_name(
            manifest_file.stem + "_summary.json"
        )
        if candidate.is_file():
            resolved_summary = candidate.resolve()
    if resolved_summary is not None:
        input_sha256[resolved_summary.name] = _sha256_file(resolved_summary)

    summary_check, summary_errors = _check_summary(
        resolved_summary,
        manifest_sha256,
        rows,
    )
    integrity_errors.extend(summary_errors)

    # Coherence des lignes du manifeste avec les fichiers du dataset.
    seen_in_manifest: set[str] = set()
    for line, row in enumerate(rows, start=2):
        name = row.get("image", "")
        known = images.get(name)
        if known is None:
            # Deja signale par validate_manifest (image inconnue).
            continue
        seen_in_manifest.add(name)

        source_split = row.get("source_split", "")
        if source_split and source_split != known.split:
            integrity_errors.append(
                f"Ligne {line} ({name}) : source_split={source_split!r} "
                f"mais l'image est dans {known.split!r}."
            )

        relative_image = row.get("image_path", "")
        if relative_image:
            expected_relative = f"{known.split}/images/{known.name}"
            if relative_image.replace("\\", "/") != expected_relative:
                integrity_errors.append(
                    f"Ligne {line} ({name}) : image_path={relative_image!r} "
                    f"!= {expected_relative!r}."
                )
            if not (inventory_root / relative_image).is_file():
                integrity_errors.append(
                    f"Ligne {line} ({name}) : image_path introuvable sur disque "
                    f"({relative_image})."
                )
        else:
            warnings.append(
                f"Ligne {line} ({name}) : colonne image_path absente ou vide."
            )

        relative_label = row.get("label_path", "")
        if relative_label:
            expected_label = f"{known.split}/labels/{known.stem}.txt"
            if relative_label.replace("\\", "/") != expected_label:
                integrity_errors.append(
                    f"Ligne {line} ({name}) : label_path={relative_label!r} "
                    f"!= {expected_label!r}."
                )
            if not (inventory_root / relative_label).is_file():
                integrity_errors.append(
                    f"Ligne {line} ({name}) : label_path introuvable sur disque "
                    f"({relative_label})."
                )
        else:
            warnings.append(
                f"Ligne {line} ({name}) : colonne label_path absente ou vide."
            )

    # Le manifeste doit couvrir toutes les images et uniquement elles.
    missing_images = sorted(set(images) - seen_in_manifest)
    for name in missing_images:
        integrity_errors.append(f"Image du dataset absente du manifeste : {name}")

    # Analyse des boites.
    boxes, box_warnings = _load_boxes(images)
    warnings.extend(box_warnings)
    boxes_by_image: dict[str, list[BoundingBoxStat]] = defaultdict(list)
    for box in boxes:
        boxes_by_image[box.image].append(box)

    # Regroupement par split candidat, en se basant sur les lignes valides.
    valid_rows = [
        row
        for row in rows
        if row.get("image", "") in images and row.get("new_split") in SPLIT_NAMES
    ]
    candidate_images: dict[str, list[DatasetImage]] = {split: [] for split in SPLIT_NAMES}
    candidate_boxes: dict[str, list[BoundingBoxStat]] = {split: [] for split in SPLIT_NAMES}
    candidate_groups: dict[str, list[str]] = {split: [] for split in SPLIT_NAMES}
    candidate_physical: dict[str, list[str]] = {split: [] for split in SPLIT_NAMES}
    candidate_obs: dict[str, list[str]] = {split: [] for split in SPLIT_NAMES}
    groups_transition: dict[str, dict[str, object]] = {}

    for row in valid_rows:
        name = row["image"]
        image = images[name]
        split = row["new_split"]
        candidate_images[split].append(image)
        candidate_boxes[split].extend(boxes_by_image.get(name, []))
        group_id = row.get("group_id", "")
        candidate_groups[split].append(group_id)
        for value in row.get("physical_group_ids", "").split(";"):
            if value.strip():
                candidate_physical[split].append(value.strip())
        for value in row.get("observation_ids", "").split(";"):
            if value.strip():
                candidate_obs[split].append(value.strip())

        group_entry = groups_transition.setdefault(
            group_id,
            {
                "group_id": group_id,
                "new_split": split,
                "source_splits": set(),
                "images": 0,
                "stayed": 0,
                "physical_group_ids": set(),
                "observation_ids": set(),
                "methods": set(),
            },
        )
        group_entry["source_splits"].add(image.split)  # type: ignore[union-attr]
        group_entry["images"] = int(group_entry["images"]) + 1
        if image.split == split:
            group_entry["stayed"] = int(group_entry["stayed"]) + 1
        for value in row.get("physical_group_ids", "").split(";"):
            if value.strip():
                group_entry["physical_group_ids"].add(value.strip())  # type: ignore[union-attr]
        for value in row.get("observation_ids", "").split(";"):
            if value.strip():
                group_entry["observation_ids"].add(value.strip())  # type: ignore[union-attr]
        for value in row.get("methods", "").split(";"):
            if value.strip():
                group_entry["methods"].add(value.strip())  # type: ignore[union-attr]

    candidate_split_stats: dict[str, dict[str, object]] = {}
    for split in SPLIT_NAMES:
        candidate_split_stats[split] = _aggregate_split(
            candidate_images[split],
            candidate_boxes[split],
            candidate_groups[split],
            candidate_physical[split],
            candidate_obs[split],
            target_ratio=normalized_ratios[split],
        )
    candidate_totals = {
        metric: sum(
            _as_int(candidate_split_stats[split][metric]) for split in SPLIT_NAMES
        )
        for metric in ("images", "groups", "cracks", "dents", "annotations")
    }
    _fill_shares(candidate_split_stats, candidate_totals)

    # Statistiques par split source (v2 ou autre).
    manifest_group_by_image = {
        row["image"]: row.get("group_id", "") for row in valid_rows
    }
    source_images: dict[str, list[DatasetImage]] = defaultdict(list)
    source_boxes: dict[str, list[BoundingBoxStat]] = defaultdict(list)
    for image in images.values():
        source_images[image.split].append(image)
    boxes_by_source_image: dict[str, list[BoundingBoxStat]] = defaultdict(list)
    for box in boxes:
        boxes_by_source_image[box.image].append(box)
    for image in images.values():
        source_boxes[image.split].extend(boxes_by_source_image.get(image.name, []))

    source_split_stats: dict[str, dict[str, object]] = {}
    source_order = list(SPLIT_NAMES) + sorted(
        set(source_images) - set(SPLIT_NAMES)
    )
    for split in source_order:
        source_split_stats[split] = _aggregate_split(
            source_images.get(split, []),
            source_boxes.get(split, []),
            [
                manifest_group_by_image.get(image.name, image.name)
                for image in source_images.get(split, [])
            ],
            [],
            [],
        )
    source_totals = {
        metric: sum(
            _as_int(values[metric]) for values in source_split_stats.values()
        )
        for metric in ("images", "cracks", "dents", "annotations")
    }
    source_totals["groups"] = len(
        {
            group_id
            for group_id in manifest_group_by_image.values()
            if group_id
        }
    ) or len(images)
    _fill_shares(source_split_stats, source_totals)

    # Transitions source -> candidat.
    source_to_new_images: dict[str, dict[str, int]] = {
        split: {new_split: 0 for new_split in SPLIT_NAMES}
        for split in source_order
    }
    for row in valid_rows:
        name = row["image"]
        if name in images:
            source_to_new_images[images[name].split][row["new_split"]] += 1

    group_rows: list[dict[str, object]] = []
    for group_id in sorted(groups_transition):
        entry = groups_transition[group_id]
        source_splits = sorted(entry["source_splits"])  # type: ignore[arg-type]
        new_split = str(entry["new_split"])
        stayed = len(source_splits) == 1 and source_splits[0] == new_split
        group_rows.append(
            {
                "group_id": group_id,
                "new_split": new_split,
                "source_splits": source_splits,
                "images": entry["images"],
                "stayed": stayed,
                "physical_group_ids": sorted(entry["physical_group_ids"]),  # type: ignore[arg-type]
                "observation_ids": sorted(entry["observation_ids"]),  # type: ignore[arg-type]
                "methods": sorted(entry["methods"]),  # type: ignore[arg-type]
            }
        )

    total_images = len(valid_rows)
    images_stayed = sum(
        1
        for row in valid_rows
        if images[row["image"]].split == row["new_split"]
    )
    groups_stayed = sum(1 for group in group_rows if group["stayed"])
    groups_cross_source = sum(
        1 for group in group_rows if len(group["source_splits"]) > 1  # type: ignore[arg-type]
    )
    group_audit = {
        "groups_total": len(group_rows),
        "groups_stayed_source_split": groups_stayed,
        "groups_moved_whole": len(group_rows) - groups_stayed - groups_cross_source,
        "groups_merged_from_multiple_source_splits": groups_cross_source,
        "images_total": total_images,
        "images_stayed_source_split": images_stayed,
        "images_moved": total_images - images_stayed,
    }

    # Ecarts aux ratios cibles.
    balance: dict[str, dict[str, float]] = {}
    for metric, share_key in (
        ("images", "image_share"),
        ("groups", "group_share"),
        ("annotations", "annotation_share"),
    ):
        balance[metric] = {
            split: _round(
                float(candidate_split_stats[split][share_key])
                - normalized_ratios[split]
            )
            for split in SPLIT_NAMES
        }

    stats = {
        "totals": {
            "images": len(images),
            "manifest_images": len(valid_rows),
            "groups": len(group_rows),
            "physical_groups": len(
                {value for values in candidate_physical.values() for value in values}
            ),
            "observations": len(
                {value for values in candidate_obs.values() for value in values}
            ),
            "cracks": sum(image.crack_count for image in images.values()),
            "dents": sum(image.dent_count for image in images.values()),
            "annotations": sum(
                image.crack_count + image.dent_count for image in images.values()
            ),
            "boxes_analyzed": len(boxes),
            "empty_labels": sum(
                1
                for image in images.values()
                if image.crack_count + image.dent_count == 0
            ),
        },
        "source_splits": source_split_stats,
        "candidate_splits": candidate_split_stats,
        "transitions": {
            "source_to_new_images": source_to_new_images,
            "group_audit": group_audit,
        },
        "balance_deviation": balance,
        "thresholds": dict(DEFAULT_THRESHOLDS),
    }

    parameters: dict[str, object] = {
        "dataset": dataset_root.as_posix(),
        "manifest": manifest_file.as_posix(),
        "summary": resolved_summary.as_posix() if resolved_summary else None,
        "target_ratios": {
            split: normalized_ratios[split] for split in SPLIT_NAMES
        },
        "thresholds": dict(DEFAULT_THRESHOLDS),
        "schema_version": "1.0",
    }

    return DatasetAuditResult(
        dataset_path=dataset_root,
        manifest_path=manifest_file,
        summary_path=resolved_summary,
        parameters=parameters,
        input_sha256=dict(sorted(input_sha256.items())),
        validation=validation,
        integrity_errors=integrity_errors,
        warnings=warnings,
        stats=stats,
        summary_check=summary_check,
        group_transitions=group_rows,
    )


def audit_errors(result: DatasetAuditResult) -> list[str]:
    errors = [f"Validation manifeste : {error}" for error in result.validation.errors]
    errors.extend(result.integrity_errors)
    return errors


def summarize_audit(result: DatasetAuditResult) -> str:
    errors = audit_errors(result)
    lines = [
        "=" * 68,
        "AUDIT DU MANIFESTE ET DES DISTRIBUTIONS - AEROSENSE ML",
        "=" * 68,
        f"Dataset  : {result.dataset_path}",
        f"Manifeste: {result.manifest_path}",
        f"Statut   : {'OK' if not errors else 'ECHEC'}",
        f"Images   : {result.stats['totals']['images']}",
        f"Groupes  : {result.stats['totals']['groups']}",
        f"Boites   : {result.stats['totals']['boxes_analyzed']}",
        f"Labels vides : {result.stats['totals']['empty_labels']}",
        "",
        "Distributions du split candidat :",
    ]
    for split in SPLIT_NAMES:
        values = result.stats["candidate_splits"][split]  # type: ignore[index]
        lines.append(
            f"  {split.upper():5s} | images={values['images']:5d} "
            f"({float(values['image_share']) * 100:5.2f}%) "
            f"| groupes={values['groups']:4d} "
            f"| crack={values['cracks']:5d} | dent={values['dents']:5d} "
            f"| annotations={values['annotations']:5d} "
            f"| vides={values['empty_labels']:2d}"
        )
        lines.append(
            "        "
            f"boites: area_p50={values['bbox_area_ratio_p50']:.4f} "
            f"largeur_px_p50={values['bbox_width_px_p50']:.1f} "
            f"hauteur_px_p50={values['bbox_height_px_p50']:.1f} "
            f"min_side_px_p10={values['bbox_min_side_px_p10']:.1f} "
            f"aspect_p90={values['bbox_aspect_ratio_p90']:.2f} "
            f"petites_dim={values['small_dimension_boxes']} "
            f"petites_aires={values['small_area_boxes']} "
            f"aspect_extreme={values['extreme_aspect_boxes']}"
        )

    transitions = result.stats["transitions"]  # type: ignore[index]
    group_audit = transitions["group_audit"]  # type: ignore[index]
    lines.extend(
        [
            "",
            "Transitions source -> candidat :",
            f"  Images deplacees : {group_audit['images_moved']} / "
            f"{group_audit['images_total']}",
            f"  Groupes deplaces : {group_audit['groups_moved_whole']} / "
            f"{group_audit['groups_total']}",
            "  Groupes fusionnant plusieurs splits source : "
            f"{group_audit['groups_merged_from_multiple_source_splits']}",
        ]
    )
    matrix = transitions["source_to_new_images"]  # type: ignore[index]
    for source_split in sorted(matrix):
        row = matrix[source_split]  # type: ignore[index]
        lines.append(
            f"    {source_split:5s} -> train={row.get('train', 0):4d} "
            f"valid={row.get('valid', 0):4d} test={row.get('test', 0):4d}"
        )

    summary_check = result.summary_check
    if summary_check.get("checked"):
        lines.extend(
            [
                "",
                "Resume JSON : "
                + (
                    "coherent"
                    if summary_check.get("is_consistent")
                    else "INCOHERENT"
                ),
                f"  SHA-256 manifeste : {summary_check.get('computed_manifest_sha256')}",
                f"  Resume            : {summary_check.get('path')}",
            ]
        )
    errors = audit_errors(result)
    if errors:
        lines.append("")
        lines.append(f"Erreurs ({len(errors)}) :")
        for error in errors[:30]:
            lines.append(f"  [ERREUR] {error}")
        if len(errors) > 30:
            lines.append(f"  ... {len(errors) - 30} autres erreurs")
    if result.warnings:
        lines.append("")
        lines.append(f"Avertissements ({len(result.warnings)}) :")
        for warning in result.warnings[:20]:
            lines.append(f"  [AVERTISSEMENT] {warning}")
    return "\n".join(lines)


def export_audit_reports(
    result: DatasetAuditResult,
    output_dir: str | Path,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "dataset_audit.json"
    payload = {
        "schema_version": "1.0",
        "parameters": result.parameters,
        "input_sha256": result.input_sha256,
        "is_valid": result.is_valid,
        "errors": audit_errors(result),
        "warnings": list(result.warnings),
        "validation": {
            "is_valid": result.validation.is_valid,
            "images": result.validation.images,
            "groups": result.validation.groups,
            "errors": list(result.validation.errors),
            "warnings": list(result.validation.warnings),
        },
        "summary_check": result.summary_check,
        "stats": result.stats,
    }
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    distributions_path = output_dir / "split_distributions.csv"
    with distributions_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(DISTRIBUTION_COLUMNS))
        writer.writeheader()
        for scheme, key in (
            ("source", "source_splits"),
            ("candidate", "candidate_splits"),
        ):
            split_stats = result.stats[key]  # type: ignore[index]
            for split in SPLIT_NAMES:
                if split not in split_stats:
                    continue
                row = {"scheme": scheme, "split": split}
                row.update(
                    {
                        column: split_stats[split].get(column, "")
                        for column in DISTRIBUTION_COLUMNS
                        if column not in {"scheme", "split"}
                    }
                )
                writer.writerow(row)

    transitions_path = output_dir / "group_transitions.csv"
    with transitions_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(TRANSITION_COLUMNS))
        writer.writeheader()
        for group in result.group_transitions:
            writer.writerow(
                {
                    "group_id": group["group_id"],
                    "new_split": group["new_split"],
                    "source_splits": ";".join(group["source_splits"]),  # type: ignore[arg-type]
                    "images": group["images"],
                    "stayed": "true" if group["stayed"] else "false",
                    "physical_group_ids": ";".join(group["physical_group_ids"]),  # type: ignore[arg-type]
                    "observation_ids": ";".join(group["observation_ids"]),  # type: ignore[arg-type]
                    "methods": ";".join(group["methods"]),  # type: ignore[arg-type]
                }
            )

    return {
        "report": json_path,
        "distributions": distributions_path,
        "transitions": transitions_path,
    }
