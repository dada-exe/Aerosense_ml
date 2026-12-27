r"""Regroupement des images vision pour eviter les fuites entre splits.

Trois familles de liens sont combinees :

1. Heuristique historique sur le nom de fichier
   (``^(\d+)_(\d+)_JPG_jpg\.rf\.`` -> ``aircraft_<id>``).
2. Quasi-doublons photographiques issus de l'audit pHash
   (distance de Hamming <= ``near_duplicate_max_distance``).
3. Groupes physiques / observations declares manuellement ou par
   recalage visuel documente dans ``physical_groups.csv`` et
   ``grouping_decisions.csv``.

Regles de securite :

- aucune image source n'est modifiee ou supprimee ;
- un lien manuel doit etre attribue (``reviewed_by``) ;
- un lien automatique doit fournir une methode, un score et un seuil,
  et respecter ``score >= threshold`` ;
- un lien de confiance ``low`` n'est pas applique et part en revue ;
- toute contradiction de metadonnees produit un conflit explicite ;
- la sortie est entierement deterministe pour des entrees identiques.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_SPLITS = ("train", "valid", "test")
CLASS_NAMES = {0: "crack", 1: "dent"}

PHYSICAL_REQUIRED_COLUMNS = (
    "image",
    "physical_group_id",
    "observation_id",
    "relation",
    "source",
    "confidence",
    "reviewed_by",
)
PHYSICAL_OPTIONAL_COLUMNS = ("notes", "method", "score", "threshold")

DECISION_REQUIRED_COLUMNS = (
    "decision_id",
    "image_a",
    "image_b",
    "decision",
    "relation",
    "source",
    "confidence",
    "reviewed_by",
)
DECISION_OPTIONAL_COLUMNS = ("notes",)

NEAR_DUPLICATE_REQUIRED_COLUMNS = ("image_a", "image_b", "distance")

CONFIDENCE_LEVELS = {"high", "medium", "low"}
MANUAL_SOURCES = {"manual", "human", "review"}
AUTOMATED_SOURCES = {
    "automated",
    "visual_registration",
    "sift",
    "orb",
    "phash",
}
AUTOMATED_ALLOWED_RELATIONS = {"near_duplicate"}
DECISION_VALUES = {"merge", "no_merge", "review"}

HEURISTIC_AIRCRAFT_PATTERN = re.compile(
    r"^(\d+)_(\d+)_JPG_jpg\.rf\.",
    re.IGNORECASE,
)


class GroupingError(Exception):
    """Erreur bloquante de chargement ou de regroupement."""


@dataclass(frozen=True)
class Conflict:
    code: str
    message: str
    images: tuple[str, ...] = ()
    source: str = ""
    severity: str = "error"
    line: int | None = None

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "source": self.source,
            "line": "" if self.line is None else str(self.line),
            "images": ";".join(self.images),
            "message": self.message,
        }


@dataclass(frozen=True)
class ReviewItem:
    code: str
    message: str
    images: tuple[str, ...] = ()
    source: str = ""
    line: int | None = None

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "source": self.source,
            "line": "" if self.line is None else str(self.line),
            "images": ";".join(self.images),
            "message": self.message,
        }


@dataclass(frozen=True)
class DatasetImage:
    name: str
    stem: str
    split: str
    image_path: Path
    label_path: Path
    crack_count: int = 0
    dent_count: int = 0

    @property
    def annotation_count(self) -> int:
        return self.crack_count + self.dent_count


@dataclass(frozen=True)
class PhysicalAssignment:
    image: str
    physical_group_id: str
    observation_id: str
    relation: str
    source: str
    confidence: str
    reviewed_by: str
    notes: str = ""
    method: str = ""
    score: float | None = None
    threshold: float | None = None
    line: int | None = None


@dataclass(frozen=True)
class PairDecision:
    decision_id: str
    image_a: str
    image_b: str
    decision: str
    relation: str
    source: str
    confidence: str
    reviewed_by: str
    notes: str = ""
    line: int | None = None


@dataclass(frozen=True)
class GroupInfo:
    group_id: str
    images: tuple[str, ...]
    physical_group_ids: tuple[str, ...]
    observation_ids: tuple[str, ...]
    methods: tuple[str, ...]
    source_splits: tuple[str, ...]
    crack_count: int
    dent_count: int

    @property
    def size(self) -> int:
        return len(self.images)


@dataclass
class GroupingResult:
    dataset_path: Path
    images: dict[str, DatasetImage]
    assignments: dict[str, str]
    groups: dict[str, GroupInfo]
    physical_by_image: dict[str, PhysicalAssignment] = field(default_factory=dict)
    conflicts: list[Conflict] = field(default_factory=list)
    review_items: list[ReviewItem] = field(default_factory=list)
    source_leaks: list[dict[str, object]] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)
    parameters: dict[str, object] = field(default_factory=dict)
    input_sha256: dict[str, str] = field(default_factory=dict)

    @property
    def error_conflicts(self) -> list[Conflict]:
        return [c for c in self.conflicts if c.severity == "error"]

    @property
    def warning_conflicts(self) -> list[Conflict]:
        return [c for c in self.conflicts if c.severity != "error"]


class _UnionFind:
    def __init__(self, items: Iterable[str]):
        self._parent = {item: item for item in items}

    def find(self, item: str) -> str:
        parent = self._parent[item]
        while parent != item:
            grand_parent = self._parent[parent]
            self._parent[item] = grand_parent
            item, parent = parent, grand_parent
        return item

    def union(self, a: str, b: str) -> bool:
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a == root_b:
            return False
        # Deterministic root choice: lexicographically smaller root.
        if root_a < root_b:
            self._parent[root_b] = root_a
        else:
            self._parent[root_a] = root_b
        return True


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv_rows(path: Path, required: Sequence[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Fichier CSV introuvable : {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [column for column in required if column not in fieldnames]
        if missing:
            raise ValueError(
                f"Colonnes obligatoires manquantes dans {path} : "
                f"{', '.join(missing)}"
            )
        rows = []
        for row in reader:
            rows.append(
                {
                    (key or "").strip(): (value or "").strip()
                    for key, value in row.items()
                }
            )
        return rows


def load_dataset_inventory(
    dataset_path: str | Path,
    splits: Sequence[str] = DEFAULT_SPLITS,
) -> tuple[Path, dict[str, DatasetImage]]:
    """Charge l'inventaire du dataset sans modifier aucun fichier."""
    dataset_path = Path(dataset_path).resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset introuvable : {dataset_path}")

    images: dict[str, DatasetImage] = {}
    seen_lower: dict[str, str] = {}

    for split in splits:
        image_dir = dataset_path / split / "images"
        label_dir = dataset_path / split / "labels"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Dossier images introuvable : {image_dir}")
        if not label_dir.is_dir():
            raise FileNotFoundError(f"Dossier labels introuvable : {label_dir}")

        for image_path in sorted(image_dir.iterdir(), key=lambda p: p.name.lower()):
            if not image_path.is_file():
                continue
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            key = image_path.name.lower()
            if key in seen_lower:
                raise GroupingError(
                    "Nom d'image duplique dans le dataset : "
                    f"{image_path.name} ({seen_lower[key]} et {split})"
                )
            seen_lower[key] = split

            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                raise FileNotFoundError(f"Label manquant : {label_path}")

            class_counts: dict[int, int] = defaultdict(int)
            for line_number, line in enumerate(
                label_path.read_text(encoding="utf-8-sig").splitlines(),
                1,
            ):
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 5:
                    raise ValueError(
                        f"Annotation invalide : {label_path}:{line_number} "
                        "(5 valeurs attendues)"
                    )
                try:
                    class_id = int(parts[0])
                except ValueError as exc:
                    raise ValueError(
                        f"Classe non entiere : {label_path}:{line_number}"
                    ) from exc
                if class_id not in CLASS_NAMES:
                    raise ValueError(
                        f"Classe inconnue : {label_path}:{line_number} -> {class_id}"
                    )
                class_counts[class_id] += 1

            images[image_path.name] = DatasetImage(
                name=image_path.name,
                stem=image_path.stem,
                split=split,
                image_path=image_path,
                label_path=label_path,
                crack_count=class_counts.get(0, 0),
                dent_count=class_counts.get(1, 0),
            )

    return dataset_path, images


class _ImageLookup:
    """Résolution tolérante des références d'images (avec ou sans extension)."""

    def __init__(self, images: Mapping[str, DatasetImage]):
        self._by_name = {name.lower(): name for name in images}
        by_stem: dict[str, list[str]] = defaultdict(list)
        for name, item in images.items():
            by_stem[item.stem.lower()].append(name)
        self._by_stem = by_stem

    def resolve(self, reference: str) -> tuple[str | None, str | None]:
        """Retourne (nom canonique, code d'erreur éventuel)."""
        ref = reference.strip()
        if not ref:
            return None, "empty_image_reference"
        lower = ref.lower()
        if lower in self._by_name:
            return self._by_name[lower], None
        if lower.endswith(".txt"):
            lower = lower[:-4]
            if lower in self._by_name:
                return self._by_name[lower], None
        candidates = self._by_stem.get(lower, [])
        if len(candidates) == 1:
            return candidates[0], None
        if len(candidates) > 1:
            return None, "ambiguous_image_reference"
        return None, "unknown_image"


def _load_physical_assignments(
    path: Path,
    lookup: _ImageLookup,
    conflicts: list[Conflict],
    review_items: list[ReviewItem],
) -> tuple[list[PhysicalAssignment], dict[str, PhysicalAssignment]]:
    rows = _read_csv_rows(path, PHYSICAL_REQUIRED_COLUMNS)
    assignments: list[PhysicalAssignment] = []
    applied_by_image: dict[str, PhysicalAssignment] = {}

    for line, row in enumerate(rows, start=2):
        # reviewed_by est contrôlé plus bas pour distinguer précisément
        # un lien manuel sans relecteur d'une ligne incomplète.
        missing = [
            column
            for column in PHYSICAL_REQUIRED_COLUMNS
            if column != "reviewed_by" and not row.get(column, "")
        ]
        if missing:
            conflicts.append(
                Conflict(
                    code="invalid_physical_row",
                    message=(
                        "Champs obligatoires vides : " + ", ".join(missing)
                    ),
                    images=(row.get("image", ""),) if row.get("image") else (),
                    source=path.name,
                    severity="error",
                    line=line,
                )
            )
            continue

        image, error_code = lookup.resolve(row["image"])
        if image is None:
            conflicts.append(
                Conflict(
                    code=error_code or "unknown_image",
                    message=(
                        f"Image référencee introuvable dans le dataset : "
                        f"{row['image']!r}"
                    ),
                    images=(row["image"],),
                    source=path.name,
                    severity="error",
                    line=line,
                )
            )
            continue

        confidence = row["confidence"].lower()
        source = row["source"].lower()
        relation = row["relation"].lower()
        reviewed_by = row["reviewed_by"]
        method = row.get("method", "")
        score_raw = row.get("score", "")
        threshold_raw = row.get("threshold", "")

        if confidence not in CONFIDENCE_LEVELS:
            conflicts.append(
                Conflict(
                    code="invalid_confidence",
                    message=(
                        f"Confiance inconnue {row['confidence']!r} "
                        f"(attendu : {sorted(CONFIDENCE_LEVELS)})"
                    ),
                    images=(image,),
                    source=path.name,
                    severity="error",
                    line=line,
                )
            )
            continue

        if source not in MANUAL_SOURCES and source not in AUTOMATED_SOURCES:
            conflicts.append(
                Conflict(
                    code="invalid_source",
                    message=(
                        f"Source inconnue {row['source']!r} "
                        f"(attendu : manual/human/review ou "
                        f"automatise {sorted(AUTOMATED_SOURCES)})"
                    ),
                    images=(image,),
                    source=path.name,
                    severity="error",
                    line=line,
                )
            )
            continue

        if source in MANUAL_SOURCES:
            if not reviewed_by or reviewed_by.lower() in {"automated", "none", "n/a"}:
                conflicts.append(
                    Conflict(
                        code="manual_decision_without_reviewer",
                        message=(
                            "Une décision manuelle doit indiquer un relecteur "
                            "humain dans reviewed_by."
                        ),
                        images=(image,),
                        source=path.name,
                        severity="error",
                        line=line,
                    )
                )
                continue
        else:
            if not reviewed_by:
                conflicts.append(
                    Conflict(
                        code="invalid_physical_row",
                        message=(
                            "Champs obligatoires vides : reviewed_by "
                            "(indiquer 'automated' pour un lien automatique)."
                        ),
                        images=(image,),
                        source=path.name,
                        severity="error",
                        line=line,
                    )
                )
                continue
            if relation not in AUTOMATED_ALLOWED_RELATIONS:
                conflicts.append(
                    Conflict(
                        code="automated_link_not_allowed",
                        message=(
                            f"Un lien automatique ({source}) ne peut déclarer "
                            f"qu'une relation {sorted(AUTOMATED_ALLOWED_RELATIONS)} ; "
                            f"reçu : {relation!r}."
                        ),
                        images=(image,),
                        source=path.name,
                        severity="error",
                        line=line,
                    )
                )
                continue
            if not method or not score_raw or not threshold_raw:
                conflicts.append(
                    Conflict(
                        code="automated_link_missing_evidence",
                        message=(
                            "Un lien automatique doit fournir method, score et "
                            "threshold."
                        ),
                        images=(image,),
                        source=path.name,
                        severity="error",
                        line=line,
                    )
                )
                continue
            try:
                score = float(score_raw)
                threshold = float(threshold_raw)
            except ValueError:
                conflicts.append(
                    Conflict(
                        code="automated_link_invalid_score",
                        message="score et threshold doivent être numériques.",
                        images=(image,),
                        source=path.name,
                        severity="error",
                        line=line,
                    )
                )
                continue
            if score < threshold:
                conflicts.append(
                    Conflict(
                        code="automated_link_below_threshold",
                        message=(
                            f"Score automatique {score} inférieur au seuil "
                            f"{threshold} ({method})."
                        ),
                        images=(image,),
                        source=path.name,
                        severity="error",
                        line=line,
                    )
                )
                continue
        score = None
        threshold = None
        if source in AUTOMATED_SOURCES:
            score = float(score_raw)
            threshold = float(threshold_raw)

        if confidence == "low":
            review_items.append(
                ReviewItem(
                    code="low_confidence_physical_link",
                    message=(
                        f"Lien physique de faible confiance non appliqué "
                        f"({relation}, source={source})."
                    ),
                    images=(image,),
                    source=path.name,
                    line=line,
                )
            )
            continue

        assignment = PhysicalAssignment(
            image=image,
            physical_group_id=row["physical_group_id"],
            observation_id=row["observation_id"],
            relation=relation,
            source=source,
            confidence=confidence,
            reviewed_by=reviewed_by,
            notes=row.get("notes", ""),
            method=method,
            score=score,
            threshold=threshold,
            line=line,
        )

        previous = applied_by_image.get(image)
        if previous is not None:
            same = (
                previous.physical_group_id == assignment.physical_group_id
                and previous.observation_id == assignment.observation_id
            )
            if same:
                conflicts.append(
                    Conflict(
                        code="duplicate_physical_assignment",
                        message=(
                            f"Affectation physique dupliquée pour {image} "
                            f"(lignes {previous.line} et {line})."
                        ),
                        images=(image,),
                        source=path.name,
                        severity="warning",
                        line=line,
                    )
                )
            else:
                conflicts.append(
                    Conflict(
                        code="conflicting_physical_assignment",
                        message=(
                            f"Conflit d'affectation pour {image} : "
                            f"{previous.physical_group_id}/"
                            f"{previous.observation_id} (ligne {previous.line}) "
                            f"contre {assignment.physical_group_id}/"
                            f"{assignment.observation_id} (ligne {line})."
                        ),
                        images=(image,),
                        source=path.name,
                        severity="error",
                        line=line,
                    )
                )
                review_items.append(
                    ReviewItem(
                        code="conflicting_physical_assignment",
                        message=(
                            "Deux groupes physiques/observations différents "
                            "sont déclarés pour la même image."
                        ),
                        images=(image,),
                        source=path.name,
                        line=line,
                    )
                )
            continue

        applied_by_image[image] = assignment
        assignments.append(assignment)

    return assignments, applied_by_image


def _load_pair_decisions(
    path: Path,
    lookup: _ImageLookup,
    conflicts: list[Conflict],
    review_items: list[ReviewItem],
) -> tuple[list[tuple[str, str]], set[frozenset[str]]]:
    rows = _read_csv_rows(path, DECISION_REQUIRED_COLUMNS)
    merges: list[tuple[str, str]] = []
    forbidden: set[frozenset[str]] = set()
    seen_pairs: dict[frozenset[str], PairDecision] = {}

    for line, row in enumerate(rows, start=2):
        missing = [
            column
            for column in DECISION_REQUIRED_COLUMNS
            if column != "reviewed_by" and not row.get(column, "")
        ]
        if missing:
            conflicts.append(
                Conflict(
                    code="invalid_decision_row",
                    message="Champs obligatoires vides : " + ", ".join(missing),
                    images=(),
                    source=path.name,
                    severity="error",
                    line=line,
                )
            )
            continue

        image_a, error_a = lookup.resolve(row["image_a"])
        image_b, error_b = lookup.resolve(row["image_b"])
        if image_a is None or image_b is None:
            bad = row["image_a"] if image_a is None else row["image_b"]
            conflicts.append(
                Conflict(
                    code=error_a if image_a is None else error_b or "unknown_image",
                    message=f"Image introuvable dans une décision : {bad!r}",
                    images=(bad,),
                    source=path.name,
                    severity="error",
                    line=line,
                )
            )
            continue
        if image_a == image_b:
            conflicts.append(
                Conflict(
                    code="self_pair_decision",
                    message=f"Décision entre une image et elle-même : {image_a}",
                    images=(image_a,),
                    source=path.name,
                    severity="error",
                    line=line,
                )
            )
            continue

        decision = row["decision"].lower()
        confidence = row["confidence"].lower()
        source = row["source"].lower()
        if decision not in DECISION_VALUES:
            conflicts.append(
                Conflict(
                    code="invalid_decision",
                    message=(
                        f"Décision inconnue {row['decision']!r} "
                        f"(attendu : {sorted(DECISION_VALUES)})"
                    ),
                    images=(image_a, image_b),
                    source=path.name,
                    severity="error",
                    line=line,
                )
            )
            continue
        if confidence not in CONFIDENCE_LEVELS:
            conflicts.append(
                Conflict(
                    code="invalid_confidence",
                    message=f"Confiance inconnue {row['confidence']!r}",
                    images=(image_a, image_b),
                    source=path.name,
                    severity="error",
                    line=line,
                )
            )
            continue
        if source not in MANUAL_SOURCES:
            conflicts.append(
                Conflict(
                    code="invalid_source",
                    message=(
                        f"Source inconnue pour une décision {row['source']!r} "
                        f"(attendu : {sorted(MANUAL_SOURCES)})."
                    ),
                    images=(image_a, image_b),
                    source=path.name,
                    severity="error",
                    line=line,
                )
            )
            continue
        if (
            not row["reviewed_by"]
            or row["reviewed_by"].lower() in {"automated", "none", "n/a"}
        ):
            conflicts.append(
                Conflict(
                    code="manual_decision_without_reviewer",
                    message="Une décision manuelle doit indiquer reviewed_by.",
                    images=(image_a, image_b),
                    source=path.name,
                    severity="error",
                    line=line,
                )
            )
            continue

        pair = frozenset((image_a, image_b))
        previous = seen_pairs.get(pair)
        if previous is not None and previous.decision != decision:
            conflicts.append(
                Conflict(
                    code="conflicting_pair_decisions",
                    message=(
                        f"Décisions contradictoires pour {image_a} / {image_b} : "
                        f"{previous.decision} puis {decision}."
                    ),
                    images=(image_a, image_b),
                    source=path.name,
                    severity="error",
                    line=line,
                )
            )
            continue
        if previous is not None:
            conflicts.append(
                Conflict(
                    code="duplicate_pair_decision",
                    message=(
                        f"Décision dupliquée pour {image_a} / {image_b}."
                    ),
                    images=(image_a, image_b),
                    source=path.name,
                    severity="warning",
                    line=line,
                )
            )
            continue

        decision_obj = PairDecision(
            decision_id=row["decision_id"],
            image_a=image_a,
            image_b=image_b,
            decision=decision,
            relation=row["relation"],
            source=source,
            confidence=confidence,
            reviewed_by=row["reviewed_by"],
            notes=row.get("notes", ""),
            line=line,
        )
        seen_pairs[pair] = decision_obj

        if confidence == "low" or decision == "review":
            review_items.append(
                ReviewItem(
                    code="pair_decision_needs_review",
                    message=(
                        f"Décision {decision} ({confidence}) non appliquée "
                        f"pour {image_a} / {image_b}."
                    ),
                    images=(image_a, image_b),
                    source=path.name,
                    line=line,
                )
            )
            continue
        if decision == "merge":
            merges.append((image_a, image_b))
        elif decision == "no_merge":
            forbidden.add(pair)

    return merges, forbidden


def _load_near_duplicates(
    path: Path,
    max_distance: int,
    lookup: _ImageLookup,
    forbidden_pairs: set[frozenset[str]],
    conflicts: list[Conflict],
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    rows = _read_csv_rows(path, NEAR_DUPLICATE_REQUIRED_COLUMNS)
    edges: list[tuple[str, str]] = []
    seen_pairs: set[frozenset[str]] = set()
    stats = {
        "near_duplicate_pairs_read": len(rows),
        "near_duplicate_pairs_used": 0,
        "near_duplicate_pairs_unmatched": 0,
        "near_duplicate_pairs_ignored_distance": 0,
        "near_duplicate_pairs_malformed": 0,
    }

    for line, row in enumerate(rows, start=2):
        try:
            distance = float(row["distance"])
        except (TypeError, ValueError):
            stats["near_duplicate_pairs_malformed"] += 1
            continue
        if distance > max_distance:
            stats["near_duplicate_pairs_ignored_distance"] += 1
            continue

        image_a, _ = lookup.resolve(row["image_a"])
        image_b, _ = lookup.resolve(row["image_b"])
        if image_a is None or image_b is None or image_a == image_b:
            stats["near_duplicate_pairs_unmatched"] += 1
            continue

        pair = frozenset((image_a, image_b))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)

        if pair in forbidden_pairs:
            conflicts.append(
                Conflict(
                    code="forbidden_merge_violated",
                    message=(
                        f"Une décision no_merge interdit de regrouper "
                        f"{image_a} et {image_b}, mais la similarité pHash "
                        f"({distance:g} <= {max_distance}) les relie."
                    ),
                    images=(image_a, image_b),
                    source=path.name,
                    severity="error",
                    line=line,
                )
            )
            continue

        edges.append((image_a, image_b))
        stats["near_duplicate_pairs_used"] += 1

    return edges, stats


def build_grouping(
    dataset_path: str | Path,
    *,
    near_duplicates_csv: str | Path | None = None,
    physical_groups_csv: str | Path | None = None,
    grouping_decisions_csv: str | Path | None = None,
    near_duplicate_max_distance: int = 2,
    use_filename_heuristic: bool = True,
) -> GroupingResult:
    """Construit les groupes finaux (physiques + quasi-doublons + heuristique)."""
    if near_duplicate_max_distance < 0:
        raise ValueError("near_duplicate_max_distance doit être >= 0")

    dataset_root, images = load_dataset_inventory(dataset_path)
    lookup = _ImageLookup(images)
    conflicts: list[Conflict] = []
    review_items: list[ReviewItem] = []
    input_sha256: dict[str, str] = {}

    physical_path = Path(physical_groups_csv) if physical_groups_csv else None
    decisions_path = Path(grouping_decisions_csv) if grouping_decisions_csv else None
    duplicates_path = Path(near_duplicates_csv) if near_duplicates_csv else None

    physical_assignments: list[PhysicalAssignment] = []
    applied_physical_by_image: dict[str, PhysicalAssignment] = {}
    if physical_path is not None:
        if not physical_path.is_file():
            raise FileNotFoundError(f"Fichier introuvable : {physical_path}")
        input_sha256[physical_path.name] = _sha256_file(physical_path)
        physical_assignments, applied_physical_by_image = _load_physical_assignments(
            physical_path, lookup, conflicts, review_items
        )

    pair_merges: list[tuple[str, str]] = []
    forbidden_pairs: set[frozenset[str]] = set()
    if decisions_path is not None:
        if not decisions_path.is_file():
            raise FileNotFoundError(f"Fichier introuvable : {decisions_path}")
        input_sha256[decisions_path.name] = _sha256_file(decisions_path)
        pair_merges, forbidden_pairs = _load_pair_decisions(
            decisions_path, lookup, conflicts, review_items
        )

    near_edges: list[tuple[str, str]] = []
    near_stats: dict[str, int] = {}
    if duplicates_path is not None:
        if not duplicates_path.is_file():
            raise FileNotFoundError(f"Fichier introuvable : {duplicates_path}")
        input_sha256[duplicates_path.name] = _sha256_file(duplicates_path)
        near_edges, near_stats = _load_near_duplicates(
            duplicates_path,
            near_duplicate_max_distance,
            lookup,
            forbidden_pairs,
            conflicts,
        )

    data_yaml = dataset_root / "data.yaml"
    if data_yaml.is_file():
        input_sha256["data.yaml"] = _sha256_file(data_yaml)

    union = _UnionFind(images.keys())
    method_by_image: dict[str, set[str]] = defaultdict(set)

    # 1. Heuristique nom de fichier (comportement historique du pipeline).
    heuristic_groups: dict[str, list[str]] = defaultdict(list)
    if use_filename_heuristic:
        for image_name in sorted(images, key=str.lower):
            match = HEURISTIC_AIRCRAFT_PATTERN.match(image_name)
            if match:
                heuristic_groups[f"aircraft_{match.group(1)}"].append(image_name)
    heuristic_edges = 0
    for members in heuristic_groups.values():
        members = sorted(members, key=str.lower)
        for other in members[1:]:
            union.union(members[0], other)
            method_by_image[members[0]].add("filename_heuristic")
            method_by_image[other].add("filename_heuristic")
            heuristic_edges += 1

    # 2. Quasi-doublons photographiques automatiques.
    auto_applied = 0
    for image_a, image_b in near_edges:
        if union.union(image_a, image_b):
            auto_applied += 1
        method_by_image[image_a].add("perceptual_duplicate")
        method_by_image[image_b].add("perceptual_duplicate")

    # 3. Décisions manuelles de paires.
    manual_decision_applied = 0
    for image_a, image_b in pair_merges:
        if union.union(image_a, image_b):
            manual_decision_applied += 1
        method_by_image[image_a].add("manual_decision")
        method_by_image[image_b].add("manual_decision")

    # 4. Groupes physiques et observations.
    by_physical_group: dict[str, list[str]] = defaultdict(list)
    by_observation: dict[str, list[str]] = defaultdict(list)
    physical_group_observations: dict[str, set[str]] = defaultdict(set)
    observation_physical_groups: dict[str, set[str]] = defaultdict(set)

    for assignment in physical_assignments:
        by_physical_group[assignment.physical_group_id].append(assignment.image)
        by_observation[assignment.observation_id].append(assignment.image)
        physical_group_observations[assignment.physical_group_id].add(
            assignment.observation_id
        )
        observation_physical_groups[assignment.observation_id].add(
            assignment.physical_group_id
        )
        method_by_image[assignment.image].add("physical_group")

    for group_id in sorted(by_physical_group):
        members = sorted(set(by_physical_group[group_id]), key=str.lower)
        for other in members[1:]:
            union.union(members[0], other)

    for observation_id in sorted(by_observation):
        members = sorted(set(by_observation[observation_id]), key=str.lower)
        for other in members[1:]:
            union.union(members[0], other)
        if len(observation_physical_groups[observation_id]) > 1:
            review_items.append(
                ReviewItem(
                    code="observation_shared_across_physical_groups",
                    message=(
                        f"L'observation {observation_id} est associée à plusieurs "
                        "groupes physiques : "
                        + ", ".join(sorted(observation_physical_groups[observation_id]))
                    ),
                    images=tuple(members),
                    source="physical_groups.csv",
                )
            )

    # 5. Contrôle des décisions no_merge contredites par un autre chemin.
    for pair in sorted(forbidden_pairs, key=lambda p: tuple(sorted(p))):
        image_a, image_b = sorted(pair)
        if union.find(image_a) == union.find(image_b):
            already = any(
                c.code == "forbidden_merge_violated"
                and set(c.images) == {image_a, image_b}
                for c in conflicts
            )
            if not already:
                conflicts.append(
                    Conflict(
                        code="forbidden_merge_violated",
                        message=(
                            "Une décision no_merge interdit de regrouper "
                            f"{image_a} et {image_b}, mais un autre lien les relie."
                        ),
                        images=(image_a, image_b),
                        source=decisions_path.name if decisions_path else "",
                        severity="error",
                    )
                )

    # 6. Composantes finales et identifiants déterministes.
    components: dict[str, list[str]] = defaultdict(list)
    for image_name in images:
        components[union.find(image_name)].append(image_name)

    ordered_components = sorted(
        (sorted(members, key=str.lower) for members in components.values()),
        key=lambda members: members[0].lower(),
    )

    assignments_map: dict[str, str] = {}
    groups: dict[str, GroupInfo] = {}
    source_leaks: list[dict[str, object]] = []

    for index, members in enumerate(ordered_components, start=1):
        group_id = f"group_{index:04d}"
        physical_ids = sorted(
            {
                applied_physical_by_image[name].physical_group_id
                for name in members
                if name in applied_physical_by_image
            }
        )
        observation_ids = sorted(
            {
                applied_physical_by_image[name].observation_id
                for name in members
                if name in applied_physical_by_image
            }
        )
        methods = sorted(
            {
                method
                for name in members
                for method in method_by_image.get(name, set())
            }
        )
        if not methods:
            methods = ["singleton"]
        split_set = {images[name].split for name in members}
        source_splits = [
            split for split in DEFAULT_SPLITS if split in split_set
        ] + sorted(split_set - set(DEFAULT_SPLITS))
        group_info = GroupInfo(
            group_id=group_id,
            images=tuple(members),
            physical_group_ids=tuple(physical_ids),
            observation_ids=tuple(observation_ids),
            methods=tuple(methods),
            source_splits=tuple(source_splits),
            crack_count=sum(images[name].crack_count for name in members),
            dent_count=sum(images[name].dent_count for name in members),
        )
        groups[group_id] = group_info
        for name in members:
            assignments_map[name] = group_id

        if len(physical_ids) > 1:
            review_items.append(
                ReviewItem(
                    code="multiple_physical_groups_in_group",
                    message=(
                        f"Le groupe {group_id} fusionne plusieurs groupes "
                        "physiques : " + ", ".join(physical_ids)
                    ),
                    images=group_info.images[:20],
                    source="grouping",
                )
            )
        if len(observation_ids) > 1:
            review_items.append(
                ReviewItem(
                    code="multiple_observations_in_group",
                    message=(
                        f"Le groupe {group_id} relie plusieurs observations "
                        "de dommages : " + ", ".join(observation_ids)
                    ),
                    images=group_info.images[:20],
                    source="grouping",
                )
            )
        if len(source_splits) > 1:
            source_leaks.append(
                {
                    "group_id": group_id,
                    "images": list(group_info.images),
                    "source_splits": list(source_splits),
                    "physical_group_ids": list(physical_ids),
                    "observation_ids": list(observation_ids),
                    "methods": list(methods),
                }
            )
            review_items.append(
                ReviewItem(
                    code="group_crosses_source_splits",
                    message=(
                        f"Le groupe {group_id} ({len(group_info.images)} images) "
                        "est déjà réparti entre les splits source "
                        + ", ".join(source_splits)
                        + " ; examiner sa cohérence avant reconstruction."
                    ),
                    images=group_info.images[:20],
                    source="grouping",
                )
            )

    # 7. Statistiques.
    error_count = sum(1 for c in conflicts if c.severity == "error")
    warning_count = len(conflicts) - error_count
    stats = {
        "images": len(images),
        "groups": len(groups),
        "multi_image_groups": sum(1 for g in groups.values() if g.size > 1),
        "singleton_groups": sum(1 for g in groups.values() if g.size == 1),
        "images_with_physical_group": len(applied_physical_by_image),
        "physical_groups": len(
            {a.physical_group_id for a in physical_assignments}
        ),
        "observations": len({a.observation_id for a in physical_assignments}),
        "heuristic_edges": heuristic_edges,
        "perceptual_duplicate_edges": auto_applied,
        "manual_decision_edges": manual_decision_applied,
        "conflicts_error": error_count,
        "conflicts_warning": warning_count,
        "review_items": len(review_items),
        "source_groups_crossing_splits": len(source_leaks),
        **near_stats,
    }

    parameters: dict[str, object] = {
        "dataset": dataset_root.as_posix(),
        "near_duplicate_max_distance": near_duplicate_max_distance,
        "near_duplicate_metric": "perceptual_hash_hamming_distance",
        "use_filename_heuristic": use_filename_heuristic,
        "physical_groups_csv": (
            physical_path.as_posix() if physical_path is not None else None
        ),
        "grouping_decisions_csv": (
            decisions_path.as_posix() if decisions_path is not None else None
        ),
        "near_duplicates_csv": (
            duplicates_path.as_posix() if duplicates_path is not None else None
        ),
    }

    return GroupingResult(
        dataset_path=dataset_root,
        images=images,
        assignments=assignments_map,
        groups=groups,
        physical_by_image=dict(sorted(applied_physical_by_image.items())),
        conflicts=conflicts,
        review_items=review_items,
        source_leaks=source_leaks,
        stats=stats,
        parameters=parameters,
        input_sha256=dict(sorted(input_sha256.items())),
    )


def summarize_grouping(result: GroupingResult) -> str:
    lines = [
        "=" * 62,
        "REGROUPEMENT VISION - AEROSENSE ML",
        "=" * 62,
        f"Dataset               : {result.dataset_path}",
        f"Images                : {result.stats['images']}",
        f"Groupes finaux        : {result.stats['groups']}",
        f"  multi-images        : {result.stats['multi_image_groups']}",
        f"  singletons          : {result.stats['singleton_groups']}",
        f"Images avec groupe physique : {result.stats['images_with_physical_group']}",
        f"Groupes physiques     : {result.stats['physical_groups']}",
        f"Observations          : {result.stats['observations']}",
        f"Liens heuristiques    : {result.stats['heuristic_edges']}",
        f"Liens pHash utilises  : {result.stats['perceptual_duplicate_edges']}",
        f"Liens manuels (paires): {result.stats['manual_decision_edges']}",
        f"Conflits (erreurs)    : {result.stats['conflicts_error']}",
        f"Conflits (avertiss.)  : {result.stats['conflicts_warning']}",
        f"Groupes v2 deja a cheval sur plusieurs splits : "
        f"{result.stats['source_groups_crossing_splits']}",
        f"Elements a examiner   : {len(result.review_items)}",
    ]
    for conflict in result.conflicts[:20]:
        location = f" ({conflict.source}:{conflict.line})" if conflict.line else ""
        lines.append(
            f"[{conflict.severity.upper()}] {conflict.code}{location} : "
            f"{conflict.message}"
        )
    for item in result.source_leaks[:10]:
        lines.append(
            f"[FUITE v2] {item['group_id']} -> splits {item['source_splits']} "
            f"({len(item['images'])} images)"
        )
    if len(result.source_leaks) > 10:
        lines.append(
            f"... {len(result.source_leaks) - 10} autres groupes concernes"
        )
    return "\n".join(lines)


def export_grouping_reports(
    result: GroupingResult,
    output_dir: str | Path,
    prefix: str = "grouping",
) -> dict[str, Path]:
    """Écrit les rapports d'audit (groupes, conflits, revue, synthèse JSON)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    groups_path = output_dir / f"{prefix}_groups.csv"
    with groups_path.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = [
            "group_id",
            "image",
            "source_split",
            "physical_group_id",
            "observation_id",
            "methods",
            "crack_count",
            "dent_count",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for group_id in sorted(result.groups):
            group = result.groups[group_id]
            for image_name in group.images:
                image = result.images[image_name]
                physical = result.physical_by_image.get(image_name)
                assignment_pg = physical.physical_group_id if physical else ""
                assignment_obs = physical.observation_id if physical else ""
                writer.writerow(
                    {
                        "group_id": group_id,
                        "image": image_name,
                        "source_split": image.split,
                        "physical_group_id": assignment_pg,
                        "observation_id": assignment_obs,
                        "methods": ";".join(group.methods),
                        "crack_count": image.crack_count,
                        "dent_count": image.dent_count,
                    }
                )

    conflicts_path = output_dir / f"{prefix}_conflicts.csv"
    with conflicts_path.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = ["code", "severity", "source", "line", "images", "message"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for conflict in result.conflicts:
            writer.writerow(conflict.to_dict())

    review_path = output_dir / f"{prefix}_review.csv"
    with review_path.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = ["code", "source", "line", "images", "message"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in result.review_items:
            writer.writerow(item.to_dict())

    report_path = output_dir / f"{prefix}_report.json"
    payload = {
        "schema_version": "1.0",
        "parameters": result.parameters,
        "input_sha256": result.input_sha256,
        "stats": result.stats,
        "conflicts": [c.to_dict() for c in result.conflicts],
        "review_items": [r.to_dict() for r in result.review_items],
        "source_leaks": result.source_leaks,
    }
    report_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return {
        "groups": groups_path,
        "conflicts": conflicts_path,
        "review": review_path,
        "report": report_path,
    }
