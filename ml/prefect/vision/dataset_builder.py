"""Construction sure d'une nouvelle version de dataset a partir d'un manifeste.

Le module materialise un manifeste de split valide dans un nouveau dossier de
dataset YOLO. Il applique des garde-fous stricts :

- la source (par exemple ``aircraft_damage_detection_v2``) n'est jamais modifiee ;
- une cible deja existante n'est jamais ecrasee (aucune option d'ecrasement) ;
- la cible ne peut pas etre la source ni se trouver a l'interieur de la source ;
- le manifeste est valide contre l'inventaire reel de la source (couverture,
  unicite, absence de fuite de groupe / groupe physique / observation) ;
- le resume JSON du manifeste, s'il est present, doit avoir le meme SHA-256 ;
- chaque ligne du manifeste doit etre coherente avec la source
  (``source_split``, ``image_path``, ``label_path``, compteurs de classes) ;
- les empreintes SHA-256 de toutes les images et de tous les labels sont
  calculees, puis re-verifiees apres copie ;
- l'ecriture se fait dans un dossier temporaire proche de la cible puis
  renommage atomique ; en cas d'echec, seul ce dossier temporaire est nettoye.

Le mode ``dry_run=True`` effectue tous les controles et calcule le plan sans
rien ecrire sur disque. Le dataset source et les manifestes ne sont jamais
modifies.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from .grouping import CLASS_NAMES, GroupingError, load_dataset_inventory
from .split_builder import (
    SPLIT_NAMES,
    ManifestValidationReport,
    read_manifest,
    validate_manifest,
)

PROVENANCE_FILENAME = "dataset_provenance.json"
DATA_YAML_FILENAME = "data.yaml"


class DatasetBuildError(Exception):
    """Erreur empechant la construction du dataset."""


@dataclass(frozen=True)
class PlannedFile:
    image: str
    source_split: str
    split: str
    group_id: str
    source_image_path: Path
    source_label_path: Path
    target_image_path: str
    target_label_path: str
    image_sha256: str
    label_sha256: str
    image_bytes: int
    label_bytes: int

    def as_provenance(self) -> dict[str, object]:
        return {
            "image": self.image,
            "source_split": self.source_split,
            "split": self.split,
            "group_id": self.group_id,
            "image_path": self.target_image_path,
            "label_path": self.target_label_path,
            "image_sha256": self.image_sha256,
            "label_sha256": self.label_sha256,
            "image_bytes": self.image_bytes,
            "label_bytes": self.label_bytes,
        }


@dataclass
class DatasetBuildResult:
    source_path: Path
    manifest_path: Path
    summary_path: Path | None
    target_path: Path
    dry_run: bool
    validation: ManifestValidationReport
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    files: list[PlannedFile] = field(default_factory=list)
    stats: dict[str, object] = field(default_factory=dict)
    input_sha256: dict[str, str] = field(default_factory=dict)
    manifest_sha256: str = ""
    target_created: bool = False
    provenance_sha256: str | None = None
    parameters: dict[str, object] = field(default_factory=dict)

    @property
    def provenance_path(self) -> Path:
        return self.target_path / PROVENANCE_FILENAME

    @property
    def data_yaml_path(self) -> Path:
        return self.target_path / DATA_YAML_FILENAME

    @property
    def is_valid(self) -> bool:
        return self.validation.is_valid and not self.errors


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_summary(
    manifest_path: Path,
    summary_path: str | Path | None,
) -> Path | None:
    if summary_path is not None:
        resolved = Path(summary_path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Résumé introuvable : {resolved}")
        return resolved
    candidate = manifest_path.with_name(manifest_path.stem + "_summary.json")
    if candidate.is_file():
        return candidate.resolve()
    return None


def _check_summary_sha(
    summary_file: Path | None,
    manifest_sha256: str,
    errors: list[str],
) -> str | None:
    if summary_file is None:
        return None
    try:
        payload = json.loads(summary_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"Résumé JSON illisible ({summary_file}) : {exc}")
        return None
    recorded = payload.get("manifest_sha256") if isinstance(payload, dict) else None
    if not isinstance(recorded, str) or not recorded:
        errors.append(
            "Résumé JSON sans champ 'manifest_sha256' exploitable : "
            f"{summary_file}"
        )
        return recorded if isinstance(recorded, str) else None
    if recorded != manifest_sha256:
        errors.append(
            "SHA-256 du manifeste différent du résumé JSON : "
            f"{recorded!r} != {manifest_sha256!r}."
        )
    return recorded


def _parse_int(value: object) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _build_stats(
    rows: Sequence[Mapping[str, str]],
    files: Sequence[PlannedFile],
) -> dict[str, object]:
    totals = {
        "images": len(files),
        "groups": 0,
        "physical_groups": 0,
        "observations": 0,
        "cracks": 0,
        "dents": 0,
        "annotations": 0,
        "empty_labels": 0,
        "image_bytes": sum(item.image_bytes for item in files),
        "label_bytes": sum(item.label_bytes for item in files),
    }
    per_split: dict[str, dict[str, int]] = {}
    files_by_image = {item.image: item for item in files}
    group_ids: set[str] = set()
    physical_ids: set[str] = set()
    observation_ids: set[str] = set()

    for split in SPLIT_NAMES:
        selected_rows = [row for row in rows if row.get("new_split") == split]
        selected_files = [
            files_by_image[row["image"]]
            for row in selected_rows
            if row.get("image") in files_by_image
        ]
        split_groups = {
            row.get("group_id", "")
            for row in selected_rows
            if row.get("group_id", "")
        }
        split_physical = {
            value.strip()
            for row in selected_rows
            for value in row.get("physical_group_ids", "").split(";")
            if value.strip()
        }
        split_observations = {
            value.strip()
            for row in selected_rows
            for value in row.get("observation_ids", "").split(";")
            if value.strip()
        }
        cracks = sum(_parse_int(row.get("crack_count", "0")) or 0 for row in selected_rows)
        dents = sum(_parse_int(row.get("dent_count", "0")) or 0 for row in selected_rows)
        empty = sum(
            1
            for row in selected_rows
            if (_parse_int(row.get("crack_count", "0")) or 0) == 0
            and (_parse_int(row.get("dent_count", "0")) or 0) == 0
        )
        per_split[split] = {
            "images": len(selected_files),
            "groups": len(split_groups),
            "physical_groups": len(split_physical),
            "observations": len(split_observations),
            "cracks": cracks,
            "dents": dents,
            "annotations": cracks + dents,
            "empty_labels": empty,
            "image_bytes": sum(item.image_bytes for item in selected_files),
            "label_bytes": sum(item.label_bytes for item in selected_files),
        }
        totals["cracks"] += cracks
        totals["dents"] += dents
        totals["annotations"] += cracks + dents
        totals["empty_labels"] += empty
        group_ids.update(split_groups)
        physical_ids.update(split_physical)
        observation_ids.update(split_observations)

    totals["groups"] = len(group_ids)
    totals["physical_groups"] = len(physical_ids)
    totals["observations"] = len(observation_ids)
    return {
        "totals": totals,
        "per_split": per_split,
        "files_verified": len(files),
    }


def _plan_files(
    source_root: Path,
    rows: Sequence[Mapping[str, str]],
    images: Mapping[str, object],
    *,
    errors: list[str],
) -> list[PlannedFile]:
    """Construit le plan de copie ordonne et verifie la coherence des lignes."""
    split_order = {split: index for index, split in enumerate(SPLIT_NAMES)}
    ordered_rows = sorted(
        enumerate(rows, start=2),
        key=lambda item: (
            split_order.get(str(item[1].get("new_split", "")), 99),
            str(item[1].get("image", "")).lower(),
            item[0],
        ),
    )
    files: list[PlannedFile] = []
    seen: set[str] = set()

    for line, row in ordered_rows:
        name = str(row.get("image", "")).strip()
        known = images.get(name)
        if known is None:
            continue  # deja signale par validate_manifest
        if name in seen:
            continue  # deja signale par validate_manifest (doublon)
        seen.add(name)

        split = str(row.get("new_split", "")).strip()
        source_split = str(row.get("source_split", "")).strip()
        if source_split and source_split != known.split:  # type: ignore[attr-defined]
            errors.append(
                f"Ligne {line} ({name}) : source_split={source_split!r} "
                f"mais l'image est dans {known.split!r}."  # type: ignore[attr-defined]
            )

        expected_image_rel = f"{known.split}/images/{known.name}"  # type: ignore[attr-defined]
        expected_label_rel = f"{known.split}/labels/{known.stem}.txt"  # type: ignore[attr-defined]
        manifest_image_rel = str(row.get("image_path", "")).strip()
        manifest_label_rel = str(row.get("label_path", "")).strip()
        if manifest_image_rel and (
            manifest_image_rel.replace("\\", "/") != expected_image_rel
        ):
            errors.append(
                f"Ligne {line} ({name}) : image_path={manifest_image_rel!r} "
                f"!= {expected_image_rel!r}."
            )
        if manifest_label_rel and (
            manifest_label_rel.replace("\\", "/") != expected_label_rel
        ):
            errors.append(
                f"Ligne {line} ({name}) : label_path={manifest_label_rel!r} "
                f"!= {expected_label_rel!r}."
            )

        expected_cracks = int(known.crack_count)  # type: ignore[attr-defined]
        expected_dents = int(known.dent_count)  # type: ignore[attr-defined]
        cracks = _parse_int(row.get("crack_count", ""))
        dents = _parse_int(row.get("dent_count", ""))
        if cracks is None or dents is None:
            errors.append(
                f"Ligne {line} ({name}) : compteurs crack_count/dent_count "
                "absents ou non entiers."
            )
        elif cracks != expected_cracks or dents != expected_dents:
            errors.append(
                f"Ligne {line} ({name}) : compteurs ({cracks}/{dents}) differents "
                f"des annotations reelles ({expected_cracks}/{expected_dents})."
            )

        try:
            image_sha = _sha256_file(known.image_path)  # type: ignore[attr-defined]
            label_sha = _sha256_file(known.label_path)  # type: ignore[attr-defined]
            image_bytes = known.image_path.stat().st_size  # type: ignore[attr-defined]
            label_bytes = known.label_path.stat().st_size  # type: ignore[attr-defined]
        except OSError as exc:
            errors.append(f"Lecture impossible pour {name} : {exc}")
            continue

        files.append(
            PlannedFile(
                image=name,
                source_split=known.split,  # type: ignore[attr-defined]
                split=split,
                group_id=str(row.get("group_id", "")).strip(),
                source_image_path=known.image_path,  # type: ignore[attr-defined]
                source_label_path=known.label_path,  # type: ignore[attr-defined]
                target_image_path=f"{split}/images/{name}",
                target_label_path=f"{split}/labels/{known.stem}.txt",  # type: ignore[attr-defined]
                image_sha256=image_sha,
                label_sha256=label_sha,
                image_bytes=image_bytes,
                label_bytes=label_bytes,
            )
        )

    return files


def _render_data_yaml(target_root: Path) -> str:
    lines = [
        f"path: {target_root.as_posix()}",
        "train: train/images",
        "val: valid/images",
        "test: test/images",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ]
    for class_id in sorted(CLASS_NAMES):
        lines.append(f"  {class_id}: {CLASS_NAMES[class_id]}")
    return "\n".join(lines) + "\n"


def _render_provenance(
    result: DatasetBuildResult,
    data_yaml_sha256: str,
) -> str:
    payload = {
        "schema_version": "1.0",
        "dataset_version": result.target_path.name,
        "dry_run": False,
        "source_dataset": result.source_path.as_posix(),
        "manifest": result.manifest_path.as_posix(),
        "manifest_sha256": result.manifest_sha256,
        "summary": result.summary_path.as_posix()
        if result.summary_path is not None
        else None,
        "summary_sha256": result.input_sha256.get(result.summary_path.name)
        if result.summary_path is not None
        else None,
        "data_yaml_sha256": data_yaml_sha256,
        "parameters": dict(result.parameters),
        "input_sha256": dict(sorted(result.input_sha256.items())),
        "stats": result.stats,
        "files": [item.as_provenance() for item in result.files],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def _copy_file_verified(source: Path, destination: Path, expected_sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if not destination.is_file():
        raise DatasetBuildError(f"Copie absente après opération : {destination}")
    actual = _sha256_file(destination)
    if actual != expected_sha256:
        raise DatasetBuildError(
            f"Empreinte SHA-256 différente après copie de {source.name} : "
            f"{actual} != {expected_sha256}."
        )


def resolve_build_target(
    *,
    version: str | None = None,
    output: str | Path | None = None,
    processed_vision: str | Path | None = None,
) -> Path:
    """Résout la cible d'une nouvelle version sans jamais écraser l'existant.

    ``output`` est prioritaire sur ``version`` ; sans l'un ni l'autre une
    ``ValueError`` est levée. Les versions historiques ``v1`` et ``v2`` sont
    refusées.
    """
    if output:
        return Path(output).expanduser()
    if not version:
        raise ValueError(
            "Préciser --version v3 (ou supérieur) ou --output <dossier>."
        )
    match = re.fullmatch(r"v(\d+)", str(version).strip())
    if match is None:
        raise ValueError(
            f"Version invalide : {version!r} (format attendu : v3, v4, ...)."
        )
    number = int(match.group(1))
    if number < 3:
        raise ValueError(
            f"La version v{number} est historique et immuable "
            "(v1 et v2 ne doivent jamais être écrasées)."
        )
    if processed_vision is None:
        raise ValueError("paths.processed_vision est obligatoire.")
    return Path(processed_vision).expanduser() / (
        f"aircraft_damage_detection_v{number}"
    )


def build_dataset(
    source_dataset: str | Path,
    manifest_path: str | Path,
    target_dataset: str | Path,
    *,
    summary_path: str | Path | None = None,
    dry_run: bool = False,
) -> DatasetBuildResult:
    """Construit un nouveau dataset YOLO a partir d'un manifeste valide."""
    source_root = Path(source_dataset).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Dataset source introuvable : {source_root}")
    manifest_file = Path(manifest_path).resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Manifeste introuvable : {manifest_file}")
    target_root = Path(target_dataset).resolve()
    summary_file = _resolve_summary(manifest_file, summary_path)

    inventory_root, images = load_dataset_inventory(source_root)
    if inventory_root != source_root:
        raise DatasetBuildError(
            f"Inventaire incohérent : {inventory_root} != {source_root}."
        )

    rows = read_manifest(manifest_file)
    validation = validate_manifest(rows, known_images=images.keys())
    errors: list[str] = []
    warnings: list[str] = []

    if target_root.exists():
        errors.append(
            f"La cible existe déjà, refus d'écraser un dataset existant : "
            f"{target_root}"
        )
    if target_root == source_root or source_root in target_root.parents:
        errors.append(
            "La cible ne peut pas être la source ni se trouver à l'intérieur "
            f"de la source : {target_root}"
        )

    manifest_sha256 = _sha256_file(manifest_file)
    _check_summary_sha(summary_file, manifest_sha256, errors)

    input_sha256: dict[str, str] = {manifest_file.name: manifest_sha256}
    if summary_file is not None:
        input_sha256[summary_file.name] = _sha256_file(summary_file)
    source_data_yaml = source_root / DATA_YAML_FILENAME
    if source_data_yaml.is_file():
        input_sha256["source_data.yaml"] = _sha256_file(source_data_yaml)

    files = _plan_files(source_root, rows, images, errors=errors)
    stats = _build_stats(rows, files)

    result = DatasetBuildResult(
        source_path=source_root,
        manifest_path=manifest_file,
        summary_path=summary_file,
        target_path=target_root,
        dry_run=dry_run,
        validation=validation,
        errors=errors,
        warnings=warnings,
        files=files,
        stats=stats,
        input_sha256=dict(sorted(input_sha256.items())),
        manifest_sha256=manifest_sha256,
        parameters={
            "schema_version": "1.0",
            "dry_run": dry_run,
            "verify_sha256_after_copy": True,
            "never_overwrite": True,
        },
    )

    if dry_run or not result.is_valid:
        return result

    data_yaml_text = _render_data_yaml(target_root)
    data_yaml_sha256 = _sha256_bytes(data_yaml_text.encode("utf-8"))

    target_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{target_root.name}.tmp-", dir=target_root.parent)
    )
    try:
        for item in result.files:
            _copy_file_verified(
                item.source_image_path,
                staging / item.target_image_path,
                item.image_sha256,
            )
            _copy_file_verified(
                item.source_label_path,
                staging / item.target_label_path,
                item.label_sha256,
            )

        (staging / DATA_YAML_FILENAME).write_bytes(data_yaml_text.encode("utf-8"))
        provenance_text = _render_provenance(result, data_yaml_sha256)
        provenance_bytes = provenance_text.encode("utf-8")
        (staging / PROVENANCE_FILENAME).write_bytes(provenance_bytes)
        provenance_sha256 = _sha256_bytes(provenance_bytes)

        if target_root.exists():
            raise DatasetBuildError(
                f"La cible est apparue pendant la construction : {target_root}"
            )
        staging.rename(target_root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    result.target_created = True
    result.provenance_sha256 = provenance_sha256
    return result


def build_errors(result: DatasetBuildResult) -> list[str]:
    errors = [f"Validation manifeste : {error}" for error in result.validation.errors]
    errors.extend(result.errors)
    return errors


def summarize_build(result: DatasetBuildResult) -> str:
    errors = build_errors(result)
    mode = "SIMULATION (--dry-run)" if result.dry_run else "ÉCRITURE"
    lines = [
        "=" * 68,
        "CONSTRUCTION DU DATASET - AEROSENSE ML",
        "=" * 68,
        f"Mode        : {mode}",
        f"Source      : {result.source_path}",
        f"Manifeste   : {result.manifest_path}",
        f"Résumé      : {result.summary_path}",
        f"Cible       : {result.target_path}",
        f"SHA-256 manifeste : {result.manifest_sha256}",
        f"Statut      : {'OK' if not errors else 'ECHEC'}",
        f"Images      : {len(result.files)}",
    ]
    totals = result.stats.get("totals", {})
    if isinstance(totals, dict):
        lines.extend(
            [
                f"Groupes     : {totals.get('groups', 0)}",
                f"Crack / dent: {totals.get('cracks', 0)} / {totals.get('dents', 0)}",
                f"Labels vides: {totals.get('empty_labels', 0)}",
                f"Octets images / labels : "
                f"{totals.get('image_bytes', 0)} / {totals.get('label_bytes', 0)}",
            ]
        )
    per_split = result.stats.get("per_split", {})
    if isinstance(per_split, dict):
        lines.append("")
        lines.append("Répartition cible :")
        for split in SPLIT_NAMES:
            values = per_split.get(split, {})
            if not isinstance(values, dict):
                continue
            lines.append(
                f"  {split.upper():5s} | images={values.get('images', 0):5d} "
                f"| groupes={values.get('groups', 0):4d} "
                f"| crack={values.get('cracks', 0):5d} "
                f"| dent={values.get('dents', 0):5d} "
                f"| vides={values.get('empty_labels', 0):2d}"
            )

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

    if result.target_created:
        lines.extend(
            [
                "",
                "Dataset créé :",
                f"  dossier    : {result.target_path}",
                f"  data.yaml  : {result.data_yaml_path}",
                f"  provenance : {result.provenance_path}",
                f"  SHA-256 provenance : {result.provenance_sha256}",
            ]
        )
    elif result.dry_run and not errors:
        lines.extend(
            [
                "",
                "Simulation terminée : aucun fichier écrit.",
                "Relancer sans --dry-run pour matérialiser cette version.",
            ]
        )
    return "\n".join(lines)
