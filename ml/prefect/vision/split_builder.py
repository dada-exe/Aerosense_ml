"""Construction et validation d'un manifeste de split sans fuite de groupes.

Le module ne copie ni ne modifie aucune image : il produit uniquement un
manifeste CSV reproductible (image -> groupe -> split) et un résumé JSON.
La création d'un nouveau dataset (ex. ``v3``) reste une décision séparée,
prise après revue du manifeste.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from PIL import Image

from .grouping import GroupingResult

SPLIT_NAMES = ("train", "valid", "test")
DEFAULT_RATIOS = {"train": 0.70, "valid": 0.15, "test": 0.15}
BOX_THRESHOLDS = {
    "min_area_ratio": 0.001,
    "min_side_px": 16.0,
    "max_aspect_ratio": 8.0,
}
BOX_METRICS = (
    "small_area_boxes",
    "small_dimension_boxes",
    "extreme_aspect_boxes",
)
OPTIMIZED_METRICS = (
    "images",
    "cracks",
    "dents",
    "empty_images",
    *BOX_METRICS,
)

MANIFEST_COLUMNS = (
    "image",
    "source_split",
    "new_split",
    "group_id",
    "physical_group_ids",
    "observation_ids",
    "methods",
    "crack_count",
    "dent_count",
    "image_path",
    "label_path",
)

REQUIRED_MANIFEST_COLUMNS = ("image", "new_split", "group_id")


class SplitError(Exception):
    """Erreur générique du constructeur de split."""


class GroupingMetadataError(SplitError):
    """Le regroupement contient des conflits bloquants."""

    def __init__(self, conflicts: Iterable[object]):
        self.conflicts = list(conflicts)
        codes = sorted({getattr(c, "code", str(c)) for c in self.conflicts})
        super().__init__(
            "Conflits de métadonnées bloquants, manifeste refusé : "
            + ", ".join(codes)
        )


class SplitLeakError(SplitError):
    """Le manifeste viole la séparation par groupe."""


@dataclass(frozen=True)
class SplitParameters:
    ratios: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_RATIOS)
    )
    seed: int = 42
    restarts: int = 8
    max_iterations: int = 500

    def normalized(self) -> "SplitParameters":
        ratios = {str(k): float(v) for k, v in self.ratios.items()}
        if set(ratios) != set(SPLIT_NAMES):
            raise ValueError(
                f"Les ratios doivent porter exactement sur {SPLIT_NAMES}, "
                f"reçu : {sorted(ratios)}"
            )
        if any(value <= 0 for value in ratios.values()):
            raise ValueError("Chaque ratio de split doit être strictement positif.")
        if abs(sum(ratios.values()) - 1.0) > 1e-6:
            raise ValueError("La somme des ratios doit valoir 1.0.")
        if self.restarts < 1:
            raise ValueError("restarts doit être >= 1.")
        if self.max_iterations < 0:
            raise ValueError("max_iterations doit être >= 0.")
        return SplitParameters(
            ratios=ratios,
            seed=self.seed,
            restarts=self.restarts,
            max_iterations=self.max_iterations,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "ratios": {name: self.ratios[name] for name in SPLIT_NAMES},
            "seed": self.seed,
            "restarts": self.restarts,
            "max_iterations": self.max_iterations,
            "objective": (
                "squared_relative_imbalance_images_cracks_dents_empty_labels_"
                "box_size_flags"
            ),
            "box_thresholds": dict(BOX_THRESHOLDS),
        }


@dataclass
class ManifestValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    images: int = 0
    groups: int = 0
    group_splits: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return not self.errors


@dataclass
class SplitBuildResult:
    rows: list[dict[str, object]]
    assignment: dict[str, str]
    score: float
    actual: dict[str, dict[str, int]]
    parameters: SplitParameters
    grouping_parameters: dict[str, object]
    input_sha256: dict[str, str]
    validation: ManifestValidationReport
    stats: dict[str, object]


def _image_extra_metrics(
    result: GroupingResult,
) -> dict[str, dict[str, int]]:
    """Calcule par image les compteurs utiles a l'equilibrage des splits."""
    metrics: dict[str, dict[str, int]] = {}
    for image_name in sorted(result.images, key=str.lower):
        image = result.images[image_name]
        counts = {
            "empty_images": 1 if image.annotation_count == 0 else 0,
            "small_area_boxes": 0,
            "small_dimension_boxes": 0,
            "extreme_aspect_boxes": 0,
        }
        if image.annotation_count > 0:
            with Image.open(image.image_path) as pil_image:
                image_width, image_height = pil_image.size
            for line in image.label_path.read_text(
                encoding="utf-8-sig"
            ).splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                try:
                    width = float(parts[3])
                    height = float(parts[4])
                except ValueError:
                    continue
                if width <= 0 or height <= 0:
                    continue
                width_px = width * image_width
                height_px = height * image_height
                if width * height < BOX_THRESHOLDS["min_area_ratio"]:
                    counts["small_area_boxes"] += 1
                if min(width_px, height_px) < BOX_THRESHOLDS["min_side_px"]:
                    counts["small_dimension_boxes"] += 1
                if max(width / height, height / width) > BOX_THRESHOLDS[
                    "max_aspect_ratio"
                ]:
                    counts["extreme_aspect_boxes"] += 1
        metrics[image_name] = counts
    return metrics


def _group_stats(
    result: GroupingResult,
    image_metrics: Mapping[str, Mapping[str, int]],
) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    for group_id in sorted(result.groups):
        group = result.groups[group_id]
        stats[group_id] = {
            "images": len(group.images),
            "cracks": group.crack_count,
            "dents": group.dent_count,
            "empty_images": sum(
                image_metrics[name]["empty_images"] for name in group.images
            ),
            "small_area_boxes": sum(
                image_metrics[name]["small_area_boxes"] for name in group.images
            ),
            "small_dimension_boxes": sum(
                image_metrics[name]["small_dimension_boxes"]
                for name in group.images
            ),
            "extreme_aspect_boxes": sum(
                image_metrics[name]["extreme_aspect_boxes"]
                for name in group.images
            ),
        }
    return stats


def _actual_from_assignment(
    stats_by_group: Mapping[str, Mapping[str, int]],
    assignment: Mapping[str, str],
    splits: Sequence[str],
) -> dict[str, dict[str, int]]:
    actual = {
        split: {metric: 0 for metric in OPTIMIZED_METRICS} for split in splits
    }
    for group_id, split in assignment.items():
        for metric in OPTIMIZED_METRICS:
            actual[split][metric] += int(stats_by_group[group_id][metric])
    return actual


def _totals(stats_by_group: Mapping[str, Mapping[str, int]]) -> dict[str, int]:
    return {
        metric: sum(int(values[metric]) for values in stats_by_group.values())
        for metric in OPTIMIZED_METRICS
    }


def _score(
    stats_by_group: Mapping[str, Mapping[str, int]],
    assignment: Mapping[str, str],
    ratios: Mapping[str, float],
    splits: Sequence[str],
) -> tuple[float, dict[str, dict[str, int]]]:
    actual = _actual_from_assignment(stats_by_group, assignment, splits)
    totals = _totals(stats_by_group)
    score_value = 0.0
    for split in splits:
        for metric in OPTIMIZED_METRICS:
            target = totals[metric] * ratios[split]
            if target <= 0:
                continue
            difference = actual[split][metric] - target
            score_value += (difference / target) ** 2
    return score_value, actual


def _split_contribution(
    values: Mapping[str, int],
    totals: Mapping[str, int],
    ratio: float,
) -> float:
    contribution = 0.0
    for metric in OPTIMIZED_METRICS:
        target = totals[metric] * ratio
        if target <= 0:
            continue
        difference = values[metric] - target
        contribution += (difference / target) ** 2
    return contribution


def _initial_assignment(
    group_ids: Sequence[str],
    stats_by_group: Mapping[str, Mapping[str, int]],
    ratios: Mapping[str, float],
    splits: Sequence[str],
    rng: random.Random,
) -> dict[str, str]:
    assignment: dict[str, str] = {}
    train_ratio = ratios["train"]
    valid_ratio = ratios["valid"]
    for group_id in group_ids:
        value = rng.random()
        if value < train_ratio:
            assignment[group_id] = "train"
        elif value < train_ratio + valid_ratio:
            assignment[group_id] = "valid"
        else:
            assignment[group_id] = "test"

    # Garantir que chaque split contient au moins un groupe.
    for split in splits:
        if split in assignment.values():
            continue
        counts: dict[str, int] = defaultdict(int)
        for value in assignment.values():
            counts[value] += 1
        donor = max(
            (name for name in splits if counts[name] > 1),
            key=lambda name: (counts[name], -splits.index(name)),
        )
        candidates = [
            group_id
            for group_id in group_ids
            if assignment[group_id] == donor
        ]
        candidate = min(
            candidates,
            key=lambda g: (
                stats_by_group[g]["images"],
                stats_by_group[g]["cracks"] + stats_by_group[g]["dents"],
                g,
            ),
        )
        assignment[candidate] = split

    return assignment


def _local_search(
    assignment: Mapping[str, str],
    group_ids: Sequence[str],
    stats_by_group: Mapping[str, Mapping[str, int]],
    ratios: Mapping[str, float],
    splits: Sequence[str],
    max_iterations: int,
    totals: Mapping[str, int],
) -> tuple[dict[str, str], float, dict[str, dict[str, int]]]:
    assignment = dict(assignment)
    actual = _actual_from_assignment(stats_by_group, assignment, splits)
    group_counts: dict[str, int] = defaultdict(int)
    for split in assignment.values():
        group_counts[split] += 1

    current_score, _ = _score(stats_by_group, assignment, ratios, splits)

    for _ in range(max_iterations):
        best_delta = -1e-12
        best_move: tuple[str, str, str] | None = None

        for group_id in group_ids:
            source = assignment[group_id]
            group_stat = stats_by_group[group_id]
            for destination in splits:
                if destination == source:
                    continue
                # Ne jamais vider un split.
                if group_counts[source] <= 1:
                    continue
                source_before = actual[source]
                source_after = {
                    metric: source_before[metric] - int(group_stat[metric])
                    for metric in OPTIMIZED_METRICS
                }
                destination_before = actual[destination]
                destination_after = {
                    metric: destination_before[metric] + int(group_stat[metric])
                    for metric in OPTIMIZED_METRICS
                }
                delta = (
                    _split_contribution(source_after, totals, ratios[source])
                    + _split_contribution(
                        destination_after, totals, ratios[destination]
                    )
                    - _split_contribution(source_before, totals, ratios[source])
                    - _split_contribution(
                        destination_before, totals, ratios[destination]
                    )
                )
                if delta < best_delta:
                    best_delta = delta
                    best_move = (group_id, source, destination)

        if best_move is None:
            break

        group_id, source, destination = best_move
        for metric in OPTIMIZED_METRICS:
            value = int(stats_by_group[group_id][metric])
            actual[source][metric] -= value
            actual[destination][metric] += value
        assignment[group_id] = destination
        group_counts[source] -= 1
        group_counts[destination] += 1
        current_score, _ = _score(stats_by_group, assignment, ratios, splits)

    final_score, final_actual = _score(
        stats_by_group, assignment, ratios, splits
    )
    return assignment, final_score, final_actual


def _split_stats(
    rows: Sequence[Mapping[str, object]],
    ratios: Mapping[str, float],
    image_metrics: Mapping[str, Mapping[str, int]],
) -> dict[str, object]:
    totals: dict[str, int] = {
        "images": len(rows),
        "cracks": 0,
        "dents": 0,
        "empty_labels": 0,
        "small_area_boxes": 0,
        "small_dimension_boxes": 0,
        "extreme_aspect_boxes": 0,
        "groups": 0,
    }
    per_split: dict[str, dict[str, int]] = {}
    split_groups: dict[str, set[str]] = {split: set() for split in SPLIT_NAMES}

    for row in rows:
        split = str(row["new_split"])
        if split not in split_groups:
            continue
        split_groups[split].add(str(row["group_id"]))
        totals["cracks"] += int(row["crack_count"])
        totals["dents"] += int(row["dent_count"])
        if int(row["crack_count"]) == 0 and int(row["dent_count"]) == 0:
            totals["empty_labels"] += 1
        image_name = str(row["image"])
        for metric in BOX_METRICS:
            totals[metric] += int(image_metrics.get(image_name, {}).get(metric, 0))

    for split in SPLIT_NAMES:
        selected = [row for row in rows if row["new_split"] == split]
        per_split[split] = {
            "images": len(selected),
            "groups": len(split_groups[split]),
            "cracks": sum(int(row["crack_count"]) for row in selected),
            "dents": sum(int(row["dent_count"]) for row in selected),
            "empty_labels": sum(
                1
                for row in selected
                if int(row["crack_count"]) == 0 and int(row["dent_count"]) == 0
            ),
            "small_area_boxes": sum(
                int(image_metrics.get(str(row["image"]), {}).get("small_area_boxes", 0))
                for row in selected
            ),
            "small_dimension_boxes": sum(
                int(
                    image_metrics.get(str(row["image"]), {}).get(
                        "small_dimension_boxes", 0
                    )
                )
                for row in selected
            ),
            "extreme_aspect_boxes": sum(
                int(
                    image_metrics.get(str(row["image"]), {}).get(
                        "extreme_aspect_boxes", 0
                    )
                )
                for row in selected
            ),
        }
    totals["groups"] = len({str(row["group_id"]) for row in rows})

    return {
        "ratios": {name: float(ratios[name]) for name in SPLIT_NAMES},
        "totals": totals,
        "per_split": per_split,
    }


def build_split_manifest(
    grouping: GroupingResult,
    parameters: SplitParameters | None = None,
    *,
    strict: bool = True,
) -> SplitBuildResult:
    """Calcule un manifeste reproductible sans faire traverser les groupes."""
    params = (parameters or SplitParameters()).normalized()
    if strict and grouping.error_conflicts:
        raise GroupingMetadataError(grouping.error_conflicts)

    image_metrics = _image_extra_metrics(grouping)
    stats_by_group = _group_stats(grouping, image_metrics)
    if len(stats_by_group) < len(SPLIT_NAMES):
        raise SplitError(
            f"Au moins {len(SPLIT_NAMES)} groupes sont nécessaires pour "
            f"remplir {SPLIT_NAMES}; trouvé : {len(stats_by_group)}."
        )

    group_ids = sorted(stats_by_group)
    totals = _totals(stats_by_group)
    if totals["images"] <= 0:
        raise SplitError("Aucune image dans le regroupement.")

    best: tuple[float, dict[str, str], dict[str, dict[str, int]]] | None = None
    for restart in range(params.restarts):
        # Chaque redémarrage utilise une séquence aléatoire dérivée du seed.
        rng = random.Random(params.seed + restart)
        initial = _initial_assignment(
            group_ids,
            stats_by_group,
            params.ratios,
            SPLIT_NAMES,
            rng,
        )
        assignment, score_value, actual = _local_search(
            initial,
            group_ids,
            stats_by_group,
            params.ratios,
            SPLIT_NAMES,
            params.max_iterations,
            totals,
        )
        if best is None or score_value < best[0] - 1e-12:
            best = (score_value, assignment, actual)

    assert best is not None
    score_value, assignment, actual = best

    rows: list[dict[str, object]] = []
    for image_name in sorted(grouping.images, key=str.lower):
        image = grouping.images[image_name]
        group_id = grouping.assignments[image_name]
        group = grouping.groups[group_id]
        rows.append(
            {
                "image": image.name,
                "source_split": image.split,
                "new_split": assignment[group_id],
                "group_id": group_id,
                "physical_group_ids": ";".join(group.physical_group_ids),
                "observation_ids": ";".join(group.observation_ids),
                "methods": ";".join(group.methods),
                "crack_count": image.crack_count,
                "dent_count": image.dent_count,
                "image_path": f"{image.split}/images/{image.name}",
                "label_path": f"{image.split}/labels/{image.stem}.txt",
            }
        )

    validation = validate_manifest(
        rows,
        known_images=grouping.images.keys(),
    )
    if not validation.is_valid:
        raise SplitLeakError("; ".join(validation.errors[:5]))

    stats = _split_stats(rows, params.ratios, image_metrics)
    return SplitBuildResult(
        rows=rows,
        assignment=dict(assignment),
        score=score_value,
        actual=actual,
        parameters=params,
        grouping_parameters=dict(grouping.parameters),
        input_sha256=dict(grouping.input_sha256),
        validation=validation,
        stats=stats,
    )


def serialize_manifest(rows: Sequence[Mapping[str, object]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(MANIFEST_COLUMNS),
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row[column] for column in MANIFEST_COLUMNS})
    return buffer.getvalue().encode("utf-8")


def build_summary(
    build: SplitBuildResult,
    manifest_sha256: str,
) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "manifest_sha256": manifest_sha256,
        "grouping_parameters": build.grouping_parameters,
        "grouping_input_sha256": build.input_sha256,
        "split_parameters": build.parameters.to_dict(),
        "score": build.score,
        "stats": build.stats,
        "validation": {
            "is_valid": build.validation.is_valid,
            "images": build.validation.images,
            "groups": build.validation.groups,
            "errors": list(build.validation.errors),
            "warnings": list(build.validation.warnings),
        },
    }


def export_split_manifest(
    build: SplitBuildResult,
    output_path: str | Path,
    summary_path: str | Path | None = None,
) -> dict[str, object]:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_manifest(build.rows)
    manifest_sha256 = hashlib.sha256(payload).hexdigest()
    output_path.write_bytes(payload)

    if summary_path is None:
        summary_path = output_path.parent / (
            output_path.stem + "_summary.json"
        )
    summary_path = Path(summary_path)
    summary = build_summary(build, manifest_sha256)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def read_manifest(manifest_path: str | Path) -> list[dict[str, str]]:
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifeste introuvable : {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [
            column for column in REQUIRED_MANIFEST_COLUMNS
            if column not in fieldnames
        ]
        if missing:
            raise ValueError(
                f"Colonnes obligatoires manquantes dans {path} : "
                + ", ".join(missing)
            )
        return [
            {(key or "").strip(): (value or "").strip() for key, value in row.items()}
            for row in reader
        ]


def validate_manifest(
    rows: Sequence[Mapping[str, object]],
    *,
    known_images: Iterable[str] | None = None,
    require_all_splits: bool = True,
) -> ManifestValidationReport:
    """Vérifie l'unicité des images et l'absence de groupe à cheval."""
    report = ManifestValidationReport(images=len(rows))

    if not rows:
        report.errors.append("Manifeste vide.")
        return report

    seen_images: dict[str, int] = {}
    group_splits: dict[str, set[str]] = defaultdict(set)
    physical_splits: dict[str, set[str]] = defaultdict(set)
    observation_splits: dict[str, set[str]] = defaultdict(set)
    split_counts: dict[str, int] = defaultdict(int)

    for line, row in enumerate(rows, start=2):
        image = str(row.get("image", "")).strip()
        split = str(row.get("new_split", "")).strip()
        group_id = str(row.get("group_id", "")).strip()

        if not image:
            report.errors.append(f"Ligne {line} : image vide.")
            continue
        if not group_id:
            report.errors.append(f"Ligne {line} ({image}) : group_id vide.")
            continue
        if split not in SPLIT_NAMES:
            report.errors.append(
                f"Ligne {line} ({image}) : split invalide {split!r}."
            )
            continue

        key = image.lower()
        if key in seen_images:
            report.errors.append(
                f"Image dupliquée dans le manifeste : {image} "
                f"(lignes {seen_images[key]} et {line})."
            )
        else:
            seen_images[key] = line

        split_counts[split] += 1
        group_splits[group_id].add(split)
        for pg in str(row.get("physical_group_ids", "")).split(";"):
            pg = pg.strip()
            if pg:
                physical_splits[pg].add(split)
        for obs in str(row.get("observation_ids", "")).split(";"):
            obs = obs.strip()
            if obs:
                observation_splits[obs].add(split)

    for group_id in sorted(group_splits):
        splits = sorted(group_splits[group_id])
        report.group_splits[group_id] = tuple(splits)
        if len(splits) > 1:
            report.errors.append(
                f"Groupe {group_id} réparti sur plusieurs splits : "
                + ", ".join(splits)
            )

    for identifier, splits_map in (
        ("physical_group_id", physical_splits),
        ("observation_id", observation_splits),
    ):
        for name in sorted(splits_map):
            splits = sorted(splits_map[name])
            if len(splits) > 1:
                report.errors.append(
                    f"{identifier} {name} réparti sur plusieurs splits : "
                    + ", ".join(splits)
                )

    if require_all_splits:
        for split in SPLIT_NAMES:
            if split_counts.get(split, 0) == 0:
                report.warnings.append(f"Split vide : {split}.")

    if known_images is not None:
        expected = {str(name).lower() for name in known_images}
        actual = set(seen_images)
        for missing in sorted(expected - actual):
            report.errors.append(f"Image absente du manifeste : {missing}.")
        for unexpected in sorted(actual - expected):
            report.errors.append(
                f"Image inconnue du dataset dans le manifeste : {unexpected}."
            )

    report.groups = len(group_splits)
    return report


def assert_manifest_valid(report: ManifestValidationReport) -> None:
    if not report.is_valid:
        raise SplitLeakError("; ".join(report.errors[:10]))


def format_split_report(build: SplitBuildResult) -> str:
    stats = build.stats
    per_split = stats["per_split"]
    lines = [
        "=" * 62,
        "MANIFESTE DE SPLIT - AEROSENSE ML",
        "=" * 62,
        f"Images                : {stats['totals']['images']}",
        f"Groupes               : {stats['totals']['groups']}",
        f"Score d'équilibrage   : {build.score:.6f}",
        f"Graine (seed)         : {build.parameters.seed}",
        f"Redémarrages          : {build.parameters.restarts}",
    ]
    for split in SPLIT_NAMES:
        values = per_split[split]
        lines.append(
            f"{split.upper():6s} | images={values['images']:5d} "
            f"| groupes={values['groups']:4d} "
            f"| crack={values['cracks']:5d} "
            f"| dent={values['dents']:5d} "
            f"| labels_vides={values['empty_labels']}"
        )
    lines.append(
        "Fuites de groupes dans le nouveau manifeste : "
        f"{len(build.validation.errors)}"
    )
    return "\n".join(lines)
