"""Chargement, validation et exploration des données capteurs AeroSense.

Sources prises en charge :

- cache AE Features standardisé (produit par ``sensors prepare`` depuis les
  tables MATLAB ``Features_*.mat``) ;
- fichier SHM MATLAB ``SHM_XB2.mat`` (tableaux numériques lisibles via SciPy) ;
- inventaire et sonde sélective des métadonnées des fichiers AE Signals bas
  niveau (``Signals_*.mat`` volumineux : le payload MCOS n'est jamais chargé).

Aucun fichier brut n'est modifié. Toutes les validations retournent des
structures JSON-sérialisables.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
from scipy.io import loadmat

AE_CONDITION_PATTERN = re.compile(r"^LW(?P<lw>\d+)Int(?P<interval>\d+)$")
AE_FEATURE_FILE_PATTERN = re.compile(
    r"^Features_(?P<condition>LW(?P<lw>\d+)Int(?P<interval>\d+))Cycle\.mat$"
)
AE_SIGNAL_FILE_PATTERN = re.compile(
    r"^Signals_(?P<condition>LW(?P<lw>\d+)Int(?P<interval>\d+))Cycle\.mat$"
)
AE_FEATURE_COUNT = 201
SIGNAL_PROBE_MAX_BYTES = 1 << 20
MAT_V5_CLASS_NAMES = {
    1: "cell",
    2: "struct",
    3: "object",
    4: "char",
    5: "sparse",
    6: "double",
    7: "single",
    8: "int8",
    9: "uint8",
    10: "int16",
    11: "uint16",
    12: "int32",
    13: "uint32",
    14: "int64",
    15: "uint64",
    16: "function",
    17: "opaque",
}
MAT_V5_OPAQUE_CLASS = 17
SHM_REQUIRED_KEYS = (
    "FRF",
    "FRF_noise",
    "freq",
    "fs",
    "modal",
    "signal",
    "t",
)


class SensorDataError(ValueError):
    """Erreur de lecture ou de validation des données capteurs."""


def utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)
    return target


@dataclass(frozen=True)
class AERun:
    """Un run AE : une condition expérimentale pour un spécimen donné."""

    condition: str
    lw: int
    interval: int
    specimen: int
    time_cycle: np.ndarray
    features: np.ndarray
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class ShmData:
    """Tableaux du fichier SHM ``SHM_XB2.mat`` validés."""

    path: Path
    fs: float
    freq: np.ndarray
    t: np.ndarray
    signal: np.ndarray
    frf: np.ndarray
    frf_noise: np.ndarray
    modal: np.ndarray

    def summary(self) -> dict[str, Any]:
        return {
            "fs_hz": self.fs,
            "time_samples": int(self.t.shape[0]),
            "duration_seconds": float(self.t[-1] - self.t[0])
            if self.t.shape[0]
            else 0.0,
            "time_start": float(self.t[0]) if self.t.shape[0] else None,
            "time_end": float(self.t[-1]) if self.t.shape[0] else None,
            "freq_bins": int(self.freq.shape[0]),
            "freq_max_hz": float(self.freq[-1]) if self.freq.shape[0] else None,
            "signal_shape": list(self.signal.shape),
            "signal_dtype": str(self.signal.dtype),
            "frf_shape": list(self.frf.shape),
            "frf_dtype": str(self.frf.dtype),
            "frf_has_nonzero_imag": bool(
                np.any(np.imag(self.frf) != 0)
            ),
            "frf_noise_shape": list(self.frf_noise.shape),
            "frf_noise_dtype": str(self.frf_noise.dtype),
            "frf_noise_has_nonzero_imag": bool(
                np.any(np.imag(self.frf_noise) != 0)
            ),
            "modal_shape": list(self.modal.shape),
            "all_finite": bool(
                np.isfinite(self.signal).all()
                and np.isfinite(self.frf).all()
                and np.isfinite(self.frf_noise).all()
                and np.isfinite(self.modal).all()
                and np.isfinite(self.freq).all()
                and np.isfinite(self.t).all()
            ),
        }


def parse_ae_condition(condition: str) -> tuple[str, int, int]:
    match = AE_CONDITION_PATTERN.match(condition.strip())
    if not match:
        raise SensorDataError(
            f"Condition AE invalide : {condition!r} (attendu LW<n>Int<n>)."
        )
    return (
        match.group(0),
        int(match.group("lw")),
        int(match.group("interval")),
    )


def parse_ae_feature_filename(filename: str) -> tuple[str, int, int]:
    match = AE_FEATURE_FILE_PATTERN.match(filename)
    if not match:
        raise SensorDataError(
            f"Nom de fichier AE Features invalide : {filename!r}."
        )
    return (
        match.group("condition"),
        int(match.group("lw")),
        int(match.group("interval")),
    )


def mat_file_format(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        head = handle.read(160)
    if b"MATLAB 7.3" in head:
        return "matlab_v7_3_hdf5"
    if b"MATLAB 5.0" in head:
        return "matlab_v5"
    if head.startswith(b"\x89HDF"):
        return "hdf5"
    return "unknown"


def discover_ae_feature_files(raw_dir: str | Path) -> list[dict[str, Any]]:
    directory = Path(raw_dir).expanduser().resolve()
    if not directory.is_dir():
        raise SensorDataError(f"Dossier AE Features introuvable : {directory}")
    entries: list[dict[str, Any]] = []
    for path in sorted(directory.glob("Features_*.mat"), key=lambda p: p.name):
        condition, lw, interval = parse_ae_feature_filename(path.name)
        entries.append(
            {
                "path": path,
                "filename": path.name,
                "condition": condition,
                "lw": lw,
                "interval": interval,
                "bytes": path.stat().st_size,
                "format": mat_file_format(path),
            }
        )
    return entries


def _read_v5_tag(buffer: bytes, offset: int) -> tuple[int, int, bytes, int]:
    if offset + 4 > len(buffer):
        raise SensorDataError("Élément MAT v5 tronqué.")
    first = struct.unpack_from("<I", buffer, offset)[0]
    if first >> 16:
        tag_type = first & 0xFFFF
        size = first >> 16
        if size > 4 or offset + 8 > len(buffer):
            raise SensorDataError("Petit élément MAT v5 invalide.")
        return tag_type, size, buffer[offset + 4 : offset + 4 + size], offset + 8
    if offset + 8 > len(buffer):
        raise SensorDataError("En-tête d'élément MAT v5 tronqué.")
    tag_type = first
    size = struct.unpack_from("<I", buffer, offset + 4)[0]
    start = offset + 8
    end = start + size
    if end > len(buffer):
        raise SensorDataError("Élément MAT v5 tronqué.")
    return tag_type, size, buffer[start:end], start + ((size + 7) // 8) * 8


def _decode_v5_text(payload: bytes) -> str:
    return payload.rstrip(b"\x00").decode("utf-8", "replace")


def _parse_v5_matrix_header(body: bytes) -> dict[str, Any]:
    """Lit uniquement flags/nom/classe d'une matrice MAT v5 (sans ses données)."""
    tag_type, size, flags_payload, offset = _read_v5_tag(body, 0)
    if tag_type not in (5, 6) or size < 4:
        raise SensorDataError("Drapeaux de matrice MAT v5 invalides.")
    class_id = struct.unpack_from("<I", flags_payload, 0)[0] & 0xFF
    if class_id == MAT_V5_OPAQUE_CLASS:
        _, _, name_payload, offset = _read_v5_tag(body, offset)
        _, _, system_payload, offset = _read_v5_tag(body, offset)
        _, _, class_payload, offset = _read_v5_tag(body, offset)
        class_system = _decode_v5_text(system_payload)
        class_name = _decode_v5_text(class_payload)
        return {
            "name": _decode_v5_text(name_payload),
            "matlab_class": class_name.lower() or "opaque",
            "container": "mcos_opaque"
            if class_system.upper() == "MCOS"
            else "opaque",
            "class_system": class_system,
            "class_id": class_id,
        }
    _, _, dims_payload, offset = _read_v5_tag(body, offset)
    _, _, name_payload, offset = _read_v5_tag(body, offset)
    dims = list(
        struct.unpack(
            "<" + "i" * (len(dims_payload) // 4),
            dims_payload[: (len(dims_payload) // 4) * 4],
        )
    )
    return {
        "name": _decode_v5_text(name_payload),
        "matlab_class": MAT_V5_CLASS_NAMES.get(class_id, f"class_{class_id}"),
        "container": "matrix",
        "shape": dims,
        "class_id": class_id,
    }


def _probe_v5_signal_file(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        header = handle.read(128)
        if len(header) < 128 or b"MATLAB 5.0" not in header:
            raise SensorDataError("En-tête MAT v5 invalide.")
        handle.seek(128)
        raw_tag = handle.read(8)
        if len(raw_tag) < 8:
            raise SensorDataError("Fichier MAT v5 sans variable.")
        tag_type, size = struct.unpack("<II", raw_tag)
        if tag_type == 15:  # miCOMPRESSED
            if size > SIGNAL_PROBE_MAX_BYTES:
                raise SensorDataError(
                    "Premier élément MAT v5 trop volumineux pour une sonde "
                    "métadonnées (aucun chargement du payload)."
                )
            compressed = handle.read(size)
            if len(compressed) != size:
                raise SensorDataError("Élément compressé MAT v5 tronqué.")
            decompressor = zlib.decompressobj()
            try:
                raw = decompressor.decompress(
                    compressed, SIGNAL_PROBE_MAX_BYTES + 1
                )
            except zlib.error as exc:
                raise SensorDataError(f"Flux zlib MAT v5 invalide : {exc}") from exc
            if (
                len(raw) > SIGNAL_PROBE_MAX_BYTES
                or decompressor.unconsumed_tail
            ):
                raise SensorDataError(
                    "En-tête MAT v5 trop volumineux pour une sonde métadonnées."
                )
            inner_type, _, inner_payload, _ = _read_v5_tag(raw, 0)
            if inner_type != 14:  # miMATRIX
                raise SensorDataError("Variable MAT v5 inattendue.")
            body = inner_payload
            next_offset = 128 + 8 + size
        elif tag_type == 14:  # miMATRIX non compressée
            if size > SIGNAL_PROBE_MAX_BYTES:
                raise SensorDataError(
                    "Premier élément MAT v5 trop volumineux pour une sonde "
                    "métadonnées (aucun chargement du payload)."
                )
            body = handle.read(size)
            if len(body) != size:
                raise SensorDataError("Variable MAT v5 tronquée.")
            next_offset = 128 + 8 + ((size + 7) // 8) * 8
        else:
            raise SensorDataError(
                f"Type d'élément MAT v5 non pris en charge : {tag_type}."
            )
        variable = _parse_v5_matrix_header(body)
        payload_info: dict[str, Any] = {}
        if next_offset + 8 <= path.stat().st_size:
            handle.seek(next_offset)
            following = handle.read(8)
            if len(following) == 8:
                following_type, following_size = struct.unpack("<II", following)
                if following_type == 15:
                    payload_info["mcos_payload_compressed_bytes"] = following_size
                    payload_info["mcos_payload_element"] = "compressed"
                elif following_type == 14:
                    payload_info["mcos_payload_compressed_bytes"] = following_size
                    payload_info["mcos_payload_element"] = "matrix"
    return {
        "variables": [variable],
        "table_detected": variable.get("matlab_class") == "table",
        "format_detail": "matlab_v5",
        **payload_info,
    }


def _probe_v7_3_signal_file(path: Path) -> dict[str, Any]:
    try:
        import h5py
    except ImportError as exc:
        raise SensorDataError(
            "h5py est requis pour la sonde sélective des fichiers MAT v7.3."
        ) from exc
    variables: list[dict[str, Any]] = []
    with h5py.File(path, "r") as handle:
        # Seules les clés racine sont lues ; #refs# et #subsystem# ne sont
        # jamais parcourus et aucun dataset de données n'est chargé.
        for key in sorted(str(name) for name in handle.keys()):
            obj = handle[key]
            if not isinstance(obj, h5py.Dataset):
                continue
            raw_class = obj.attrs.get("MATLAB_class")
            if isinstance(raw_class, bytes):
                raw_class = raw_class.decode("utf-8", "replace")
            object_decode = obj.attrs.get("MATLAB_object_decode")
            if hasattr(object_decode, "item"):
                object_decode = object_decode.item()
            variables.append(
                {
                    "name": key,
                    "matlab_class": str(raw_class).lower()
                    if raw_class is not None
                    else "unknown",
                    "container": "hdf5_dataset",
                    "shape": list(obj.shape),
                    "dtype": str(obj.dtype),
                    "object_decode": object_decode,
                }
            )
        subsystem = handle.get("#subsystem#")
        subsystem_keys = (
            sorted(str(name) for name in subsystem.keys())
            if isinstance(subsystem, h5py.Group)
            else []
        )
    return {
        "variables": variables,
        "table_detected": any(
            variable.get("matlab_class") == "table" for variable in variables
        ),
        "format_detail": "matlab_v7_3_hdf5",
        "subsystem_keys": subsystem_keys,
    }


def probe_ae_signal_file(path: str | Path) -> dict[str, Any]:
    """Sonde les métadonnées d'un fichier ``Signals_*.mat`` sans payload.

    Les fichiers peuvent dépasser 5 Go et contenir une table MATLAB ``table``
    sérialisée en MCOS. La sonde ne lit que l'en-tête et de petits
    attributs/métadonnées (jamais le payload MCOS complet, jamais MATLAB) et
    renvoie un résultat JSON-sérialisable ; une erreur est consignée dans
    ``error`` sans lever d'exception.
    """
    source = Path(path).expanduser().resolve()
    result: dict[str, Any] = {
        "mode": "metadata_only",
        "payload_loaded": False,
        "variables": [],
        "table_detected": False,
        "error": None,
    }
    if not source.is_file():
        result["error"] = "SensorDataError: Fichier absent."
        return result
    try:
        file_format = mat_file_format(source)
        if file_format == "matlab_v5":
            probed = _probe_v5_signal_file(source)
        elif file_format in ("matlab_v7_3_hdf5", "hdf5"):
            probed = _probe_v7_3_signal_file(source)
        else:
            raise SensorDataError(f"Format MAT non pris en charge : {file_format}.")
        result.update(probed)
        result["format"] = file_format
    except Exception as exc:  # sonde non bloquante pour l'exploration
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def discover_ae_signal_files(raw_dir: str | Path) -> list[dict[str, Any]]:
    directory = Path(raw_dir).expanduser().resolve()
    if not directory.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for path in sorted(directory.glob("Signals_*.mat"), key=lambda p: p.name):
        match = AE_SIGNAL_FILE_PATTERN.match(path.name)
        if not match:
            continue
        entries.append(
            {
                "filename": path.name,
                "condition": match.group("condition"),
                "lw": int(match.group("lw")),
                "interval": int(match.group("interval")),
                "bytes": path.stat().st_size,
                "format": mat_file_format(path),
                "probe": probe_ae_signal_file(path),
            }
        )
    return entries


def ae_cache_dir(processed_dir: str | Path) -> Path:
    return Path(processed_dir).expanduser().resolve() / "ae_features"


def _read_feature_names_file(path: Path) -> tuple[str, ...]:
    if not path.is_file():
        raise SensorDataError(f"Fichier des noms de features introuvable : {path}")
    names = tuple(
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if len(names) != AE_FEATURE_COUNT:
        raise SensorDataError(
            f"{len(names)} features dans {path.name} au lieu de "
            f"{AE_FEATURE_COUNT}."
        )
    if len(set(names)) != len(names):
        raise SensorDataError(f"Noms de features dupliqués dans {path.name}.")
    return names


def load_ae_manifest(processed_dir: str | Path) -> dict[str, Any]:
    cache = ae_cache_dir(processed_dir)
    manifest_path = cache / "manifest.json"
    if not manifest_path.is_file():
        raise SensorDataError(
            f"Cache AE absent ({manifest_path}). Exécutez "
            "`python main.py sensors prepare`."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SensorDataError(
            f"Manifeste AE illisible ({manifest_path}) : {exc}"
        ) from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise SensorDataError("Manifeste AE invalide : schéma attendu version 1.")
    feature_names = manifest.get("feature_names")
    if (
        not isinstance(feature_names, list)
        or len(feature_names) != AE_FEATURE_COUNT
        or len(set(feature_names)) != len(feature_names)
    ):
        raise SensorDataError(
            "Manifeste AE invalide : liste de 201 noms de features attendue."
        )
    conditions = manifest.get("conditions")
    if not isinstance(conditions, dict) or not conditions:
        raise SensorDataError(
            "Manifeste AE invalide : section conditions absente ou vide."
        )
    return manifest


def _validate_numeric_2d(
    features: Any,
    time_cycle: Any,
    *,
    feature_count: int,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(features, dtype=np.float64)
    cycles = np.asarray(time_cycle, dtype=np.float64).reshape(-1)
    if matrix.ndim != 2:
        raise SensorDataError(f"{label} : features doit être une matrice 2D.")
    if matrix.shape[0] < 1 or matrix.shape[1] != feature_count:
        raise SensorDataError(
            f"{label} : {matrix.shape[1]} features au lieu de {feature_count}."
        )
    if cycles.shape[0] != matrix.shape[0]:
        raise SensorDataError(
            f"{label} : {cycles.shape[0]} cycles pour {matrix.shape[0]} lignes."
        )
    if not np.isfinite(matrix).all():
        raise SensorDataError(f"{label} : valeurs non finies dans features.")
    if not np.isfinite(cycles).all():
        raise SensorDataError(f"{label} : valeurs non finies dans time_cycle.")
    if (cycles <= 0).any():
        raise SensorDataError(f"{label} : cycles non strictement positifs.")
    if np.any(np.diff(cycles) < 0):
        raise SensorDataError(
            f"{label} : time_cycle doit être croissant (non décroissant)."
        )
    return matrix, cycles


def load_ae_run_file(
    path: str | Path,
    *,
    condition: str,
    specimen: int,
    feature_names: Sequence[str],
) -> AERun:
    cond, lw, interval = parse_ae_condition(condition)
    source = Path(path)
    if not source.is_file():
        raise SensorDataError(f"Fichier AE traité introuvable : {source}")
    try:
        data = loadmat(str(source), squeeze_me=True)
    except (OSError, ValueError) as exc:
        raise SensorDataError(f"Lecture impossible de {source} : {exc}") from exc
    if "features" not in data or "time_cycle" not in data:
        raise SensorDataError(
            f"{source.name} : variables features/time_cycle manquantes."
        )
    features, time_cycle = _validate_numeric_2d(
        data["features"],
        data["time_cycle"],
        feature_count=len(feature_names),
        label=f"{cond}/sample_{specimen:02d}",
    )
    return AERun(
        condition=cond,
        lw=lw,
        interval=interval,
        specimen=int(specimen),
        time_cycle=time_cycle,
        features=features,
        feature_names=tuple(str(name) for name in feature_names),
    )


def iter_ae_runs(processed_dir: str | Path) -> Iterator[AERun]:
    """Itère sur les runs AE du cache, dans l'ordre du manifeste."""
    cache = ae_cache_dir(processed_dir)
    manifest = load_ae_manifest(processed_dir)
    feature_names = tuple(str(name) for name in manifest["feature_names"])
    disk_names = _read_feature_names_file(cache / "feature_names.txt")
    if disk_names != feature_names:
        raise SensorDataError(
            "feature_names.txt ne correspond pas au manifeste AE."
        )
    for condition in sorted(manifest["conditions"]):
        entry = manifest["conditions"][condition]
        for sample in entry.get("samples", []):
            specimen = int(sample["specimen"])
            relative = sample.get("path")
            if not isinstance(relative, str) or not relative:
                raise SensorDataError(
                    f"Chemin de spécimen manquant pour {condition}."
                )
            yield load_ae_run_file(
                cache / relative,
                condition=condition,
                specimen=specimen,
                feature_names=feature_names,
            )


def load_ae_runs(processed_dir: str | Path) -> list[AERun]:
    return list(iter_ae_runs(processed_dir))


def validate_ae_runs(runs: Sequence[AERun]) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    conditions: dict[str, dict[str, Any]] = {}
    seen: set[tuple[str, int]] = set()
    feature_names: tuple[str, ...] | None = None
    total_windows = 0

    if not runs:
        errors.append("Aucun run AE à valider.")
    for run in runs:
        label = f"{run.condition}/sample_{run.specimen:02d}"
        if (run.condition, run.specimen) in seen:
            errors.append(f"Run dupliqué : {label}.")
        seen.add((run.condition, run.specimen))
        try:
            parsed, lw, interval = parse_ae_condition(run.condition)
        except SensorDataError as exc:
            errors.append(str(exc))
            continue
        if parsed != run.condition or (lw, interval) != (run.lw, run.interval):
            errors.append(f"{label} : métadonnées de condition incohérentes.")
        if feature_names is None:
            feature_names = run.feature_names
        elif run.feature_names != feature_names:
            errors.append(f"{label} : noms de features incohérents.")
        try:
            features, cycles = _validate_numeric_2d(
                run.features,
                run.time_cycle,
                feature_count=len(run.feature_names),
                label=label,
            )
        except SensorDataError as exc:
            errors.append(str(exc))
            continue
        total_windows += int(features.shape[0])
        node = conditions.setdefault(
            run.condition,
            {
                "lw": run.lw,
                "interval": run.interval,
                "specimens": [],
                "runs": 0,
                "windows": 0,
                "cycle_min": None,
                "cycle_max": None,
            },
        )
        node["specimens"].append(int(run.specimen))
        node["runs"] += 1
        node["windows"] += int(features.shape[0])
        cmin = float(cycles[0])
        cmax = float(cycles[-1])
        node["cycle_min"] = (
            cmin if node["cycle_min"] is None else min(node["cycle_min"], cmin)
        )
        node["cycle_max"] = (
            cmax if node["cycle_max"] is None else max(node["cycle_max"], cmax)
        )
    for condition, node in conditions.items():
        node["specimens"].sort()
        if node["runs"] != len(set(node["specimens"])):
            errors.append(f"{condition} : nombre de runs incohérent avec les spécimens.")
    if len(conditions) > 1:
        specimen_sets = {
            tuple(node["specimens"]) for node in conditions.values()
        }
        if len(specimen_sets) > 1:
            warnings.append(
                "Les conditions n'ont pas toutes le même ensemble de spécimens."
            )
    return {
        "is_valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "stats": {
            "runs": len(runs),
            "conditions": len(conditions),
            "windows": total_windows,
            "features": len(feature_names) if feature_names else 0,
            "feature_names": list(feature_names) if feature_names else [],
            "specimens": sorted({run.specimen for run in runs}),
            "by_condition": {key: conditions[key] for key in sorted(conditions)},
        },
    }


def load_shm_file(path: str | Path) -> ShmData:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise SensorDataError(f"Fichier SHM introuvable : {source}")
    try:
        raw = loadmat(str(source), squeeze_me=True, struct_as_record=False)
    except (OSError, ValueError) as exc:
        raise SensorDataError(f"Lecture SHM impossible ({source}) : {exc}") from exc
    missing = [key for key in SHM_REQUIRED_KEYS if key not in raw]
    if missing:
        raise SensorDataError(
            f"{source.name} : variable(s) SHM manquante(s) : "
            + ", ".join(missing)
            + "."
        )
    try:
        fs_array = np.asarray(raw["fs"], dtype=np.float64).reshape(-1)
        if fs_array.size != 1 or not np.isfinite(fs_array[0]) or fs_array[0] <= 0:
            raise SensorDataError(f"{source.name} : fs invalide.")
        fs = float(fs_array[0])
        freq = np.asarray(raw["freq"], dtype=np.float64).reshape(-1)
        t = np.asarray(raw["t"], dtype=np.float64).reshape(-1)
        signal = np.asarray(raw["signal"], dtype=np.float64)
        # Les FRF sont complexes (partie réelle + imaginaire) : ne pas les
        # convertir en float64, ce qui tronquerait la partie imaginaire.
        frf = np.asarray(raw["FRF"], dtype=np.complex128)
        frf_noise = np.asarray(raw["FRF_noise"], dtype=np.complex128)
        modal = np.asarray(raw["modal"], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        if isinstance(exc, SensorDataError):
            raise
        raise SensorDataError(f"{source.name} : conversion numérique impossible.") from exc
    if signal.ndim != 3:
        raise SensorDataError(
            f"{source.name} : signal doit être 3D (échantillons, canaux, groupes)."
        )
    if frf.ndim != 3:
        raise SensorDataError(
            f"{source.name} : FRF doit être 3D (fréquences, canaux, groupes)."
        )
    if frf_noise.shape != frf.shape:
        raise SensorDataError(
            f"{source.name} : FRF_noise et FRF n'ont pas la même forme."
        )
    if frf.shape[0] != freq.shape[0]:
        raise SensorDataError(
            f"{source.name} : freq et FRF n'ont pas le même nombre de lignes."
        )
    if signal.shape[0] != t.shape[0]:
        raise SensorDataError(
            f"{source.name} : t et signal n'ont pas le même nombre d'échantillons."
        )
    if modal.ndim != 4:
        raise SensorDataError(
            f"{source.name} : modal doit être 4D (10, 3, 4, 3)."
        )
    arrays = (freq, t, signal, frf, frf_noise, modal)
    if any(arr.size == 0 for arr in arrays):
        raise SensorDataError(f"{source.name} : tableau SHM vide.")
    if not all(np.isfinite(arr).all() for arr in arrays):
        raise SensorDataError(f"{source.name} : valeurs non finies dans SHM.")
    if t.size > 1 and np.any(np.diff(t) <= 0):
        raise SensorDataError(f"{source.name} : t doit être strictement croissant.")
    if freq.size > 1 and np.any(np.diff(freq) <= 0):
        raise SensorDataError(f"{source.name} : freq doit être strictement croissant.")
    return ShmData(
        path=source,
        fs=fs,
        freq=freq,
        t=t,
        signal=signal,
        frf=frf,
        frf_noise=frf_noise,
        modal=modal,
    )


def window_signal(
    signal: np.ndarray, window_size: int, overlap: float = 0.0
) -> np.ndarray:
    """Découpe un signal 1D ou (échantillons, canaux) en fenêtres glissantes."""
    if isinstance(window_size, bool) or not isinstance(window_size, (int, np.integer)):
        raise ValueError("window_size doit être un entier >= 1.")
    window = int(window_size)
    if window < 1:
        raise ValueError("window_size doit être un entier >= 1.")
    if isinstance(overlap, bool) or not isinstance(overlap, (int, float, np.floating)):
        raise ValueError("overlap doit être un nombre dans [0, 1[.")
    overlap_value = float(overlap)
    if not np.isfinite(overlap_value) or not (0.0 <= overlap_value < 1.0):
        raise ValueError("overlap doit être un nombre dans [0, 1[.")
    array = np.asarray(signal, dtype=np.float64)
    if array.ndim not in (1, 2):
        raise ValueError("signal doit être 1D ou 2D (échantillons, canaux).")
    if array.shape[0] < window:
        raise ValueError(
            f"Signal trop court ({array.shape[0]} échantillons) pour une "
            f"fenêtre de {window}."
        )
    stride = max(1, int(round(window * (1.0 - overlap_value))))
    view = np.lib.stride_tricks.sliding_window_view(array, window, axis=0)
    if array.ndim == 1:
        return np.ascontiguousarray(view[::stride])
    moved = np.moveaxis(view, -1, 1)
    return np.ascontiguousarray(moved[::stride])


def _raw_shm_info(shm_file: Path) -> dict[str, Any]:
    if not shm_file.is_file():
        return {
            "available": False,
            "filename": shm_file.name,
            "error": "Fichier SHM absent.",
        }
    data = load_shm_file(shm_file)
    return {
        "available": True,
        "filename": shm_file.name,
        "bytes": shm_file.stat().st_size,
        "sha256": sha256_file(shm_file),
        "format": mat_file_format(shm_file),
        "summary": data.summary(),
    }


def build_exploration_report(
    *,
    ae_features_dir: str | Path,
    ae_signals_dir: str | Path,
    shm_file: str | Path,
    processed_dir: str | Path,
    shm_window_seconds: float,
    shm_overlap: float,
    params_sha256: str | None = None,
) -> dict[str, Any]:
    """Construit un rapport d'exploration/validation sans modifier les sources."""
    feature_files = discover_ae_feature_files(ae_features_dir)
    for entry in feature_files:
        entry["sha256"] = sha256_file(entry["path"])
    signal_files = discover_ae_signal_files(ae_signals_dir)
    raw = {
        "ae_features": {
            "files": [
                {
                    "filename": entry["filename"],
                    "condition": entry["condition"],
                    "lw": entry["lw"],
                    "interval": entry["interval"],
                    "bytes": entry["bytes"],
                    "sha256": entry["sha256"],
                    "format": entry["format"],
                }
                for entry in feature_files
            ],
            "total_bytes": sum(entry["bytes"] for entry in feature_files),
        },
        "ae_signals": {
            "files": signal_files,
            "total_bytes": sum(entry["bytes"] for entry in signal_files),
            "tables_detected": sum(
                1
                for entry in signal_files
                if (entry.get("probe") or {}).get("table_detected")
            ),
            "probe_mode": "metadata_only",
            "payload_loaded": False,
            "note": (
                "Sonde sélective des métadonnées uniquement : aucune table "
                "MCOS ni payload volumineux n'est chargé/décodé par "
                "l'exploration ; structure observée lors d'une exploration "
                "MATLAB antérieure : tableaux Signals par condition et "
                "spécimen."
            ),
        },
        "shm": _raw_shm_info(Path(shm_file).expanduser().resolve()),
    }

    processed: dict[str, Any] = {"available": False}
    cache_manifest = ae_cache_dir(processed_dir) / "manifest.json"
    if cache_manifest.is_file():
        try:
            manifest = load_ae_manifest(processed_dir)
            feature_names = tuple(str(name) for name in manifest["feature_names"])
            validation = validate_ae_runs(list(iter_ae_runs(processed_dir)))
            processed = {
                "available": True,
                "manifest_filename": "ae_features/manifest.json",
                "manifest_sha256": sha256_file(cache_manifest),
                "source_features_count": len(feature_names),
                "validation": validation,
            }
        except SensorDataError as exc:
            processed = {"available": True, "error": str(exc)}
    else:
        processed = {
            "available": False,
            "message": (
                "Cache AE absent : exécutez `python main.py sensors prepare` "
                "pour convertir les tables MATLAB."
            ),
        }

    windowing: dict[str, Any] = {
        "window_seconds": float(shm_window_seconds),
        "overlap": float(shm_overlap),
    }
    shm_info = raw["shm"]
    if shm_info.get("available"):
        summary = shm_info["summary"]
        fs = float(summary["fs_hz"])
        n_samples = int(summary["time_samples"])
        window_samples = max(1, int(round(float(shm_window_seconds) * fs)))
        try:
            windows = window_signal(
                np.zeros(n_samples), window_samples, float(shm_overlap)
            )
            n_windows = int(windows.shape[0])
        except ValueError:
            n_windows = 0
        windowing.update(
            {
                "samples_per_window": window_samples,
                "stride_samples": max(
                    1, int(round(window_samples * (1.0 - float(shm_overlap))))
                ),
                "n_windows": n_windows,
            }
        )

    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "params_sha256": params_sha256,
        "raw": raw,
        "processed_ae": processed,
        "shm_windowing": windowing,
    }


def format_exploration_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("=" * 68)
    lines.append("EXPLORATION CAPTEURS AEROSENSE")
    lines.append("=" * 68)
    raw = report.get("raw", {})
    features = raw.get("ae_features", {}).get("files", [])
    lines.append(f"Fichiers AE Features : {len(features)}")
    for entry in features:
        lines.append(
            f"  - {entry['filename']} | {entry['condition']} | "
            f"{entry['bytes']} octets | {entry['format']}"
        )
    signals = raw.get("ae_signals", {}).get("files", [])
    lines.append(
        f"Fichiers AE Signals  : {len(signals)} "
        f"({raw.get('ae_signals', {}).get('total_bytes', 0)} octets, non chargés)"
    )
    if signals:
        lines.append(
            "  sonde métadonnées : "
            f"{raw.get('ae_signals', {}).get('tables_detected', 0)}/"
            f"{len(signals)} table(s) Signals détectée(s) (payload non chargé)"
        )
    shm = raw.get("shm", {})
    if shm.get("available"):
        summary = shm["summary"]
        lines.append(
            "SHM : "
            f"{shm['filename']} | {shm['bytes']} octets | "
            f"fs={summary['fs_hz']:g} Hz | "
            f"signal={summary['signal_shape']} | FRF={summary['frf_shape']} "
            f"({summary['frf_dtype']}) | "
            f"modal={summary['modal_shape']} | fini={summary['all_finite']}"
        )
    else:
        lines.append(f"SHM : indisponible ({shm.get('error', 'absent')})")
    windowing = report.get("shm_windowing", {})
    if "n_windows" in windowing:
        lines.append(
            f"Fenêtres SHM : {windowing['n_windows']} fenêtres de "
            f"{windowing['samples_per_window']} échantillons "
            f"(chevauchement {windowing['overlap']:g})"
        )
    processed = report.get("processed_ae", {})
    if processed.get("available") and "validation" in processed:
        validation = processed["validation"]
        stats = validation["stats"]
        lines.append(
            f"Cache AE : {stats['runs']} runs | {stats['conditions']} conditions | "
            f"{stats['windows']} fenêtres | {stats['features']} features | "
            f"valide={validation['is_valid']}"
        )
        if validation["errors"]:
            lines.append(f"  erreurs : {len(validation['errors'])}")
            for error in validation["errors"][:5]:
                lines.append(f"    - {error}")
        if validation["warnings"]:
            for warning in validation["warnings"][:5]:
                lines.append(f"  avertissement : {warning}")
    elif processed.get("available"):
        lines.append(f"Cache AE illisible : {processed.get('error')}")
    else:
        lines.append(f"Cache AE absent : {processed.get('message', '')}")
    return "\n".join(lines)
