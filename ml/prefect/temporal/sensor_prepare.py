"""Préparation du cache AE Features à partir des tables MATLAB brutes.

Les fichiers ``Features_*.mat`` contiennent des objets MATLAB ``table``
(MCOS) que SciPy ne lit pas directement. Ce module pilote le script MATLAB
``matlab/export_ae_features.m`` qui exporte des matrices numériques ``.mat``
v7 par condition et spécimen. Le cache produit est validé puis décrit par un
manifeste JSON avec empreintes SHA-256 ; les fichiers bruts ne sont jamais
modifiés.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from .sensor_data import (
    AE_FEATURE_COUNT,
    SensorDataError,
    ae_cache_dir,
    atomic_write_json,
    discover_ae_feature_files,
    iter_ae_runs,
    load_ae_manifest,
    load_ae_run_file,
    parse_ae_condition,
    sha256_file,
    utc_now,
    validate_ae_runs,
)

MATLAB_SCRIPT_DIR = Path(__file__).resolve().parent / "matlab"
MATLAB_TIMEOUT_SECONDS = 900


class SensorPrepareError(ValueError):
    """Erreur pendant la préparation du cache capteurs."""


def _matlab_quote(text: str) -> str:
    return text.replace("'", "''")


def _resolve_matlab(executable: str, *, required: bool) -> str | None:
    candidate = Path(executable).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(executable)
    if found:
        return found
    if required:
        raise SensorPrepareError(
            f"Exécutable MATLAB introuvable : {executable!r}. Installez MATLAB "
            "ou passez --matlab /chemin/vers/matlab."
        )
    return None


def _default_runner(command: list[str], *, timeout: int):
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _build_matlab_command(
    matlab_executable: str, raw_dir: Path, cache_dir: Path
) -> list[str]:
    script_dir = MATLAB_SCRIPT_DIR.resolve().as_posix()
    raw_posix = raw_dir.resolve().as_posix()
    cache_posix = cache_dir.resolve().as_posix()
    batch = (
        f"addpath('{_matlab_quote(script_dir)}'); "
        f"export_ae_features('{_matlab_quote(raw_posix)}', "
        f"'{_matlab_quote(cache_posix)}')"
    )
    return [matlab_executable, "-batch", batch]


def _read_manifest_if_present(processed_dir: Path) -> dict[str, Any] | None:
    manifest_path = ae_cache_dir(processed_dir) / "manifest.json"
    if not manifest_path.is_file():
        return None
    return load_ae_manifest(processed_dir)


def _validate_cache(processed_dir: Path) -> dict[str, Any]:
    manifest = load_ae_manifest(processed_dir)
    validation = validate_ae_runs(list(iter_ae_runs(processed_dir)))
    if not validation["is_valid"]:
        raise SensorDataError(
            "Cache AE invalide : " + " ; ".join(validation["errors"][:3])
        )
    return {"manifest": manifest, "validation": validation}


def _build_manifest(
    *,
    raw_dir: Path,
    cache_dir: Path,
    raw_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    names_path = cache_dir / "feature_names.txt"
    if not names_path.is_file():
        raise SensorPrepareError(
            "Le convertisseur MATLAB n'a pas produit feature_names.txt."
        )
    feature_names = [
        line.strip()
        for line in names_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(feature_names) != AE_FEATURE_COUNT or len(set(feature_names)) != len(
        feature_names
    ):
        raise SensorPrepareError(
            f"feature_names.txt doit contenir {AE_FEATURE_COUNT} noms uniques "
            f"(obtenu : {len(feature_names)})."
        )

    source_by_condition = {entry["condition"]: entry for entry in raw_entries}
    conditions: dict[str, Any] = {}
    for raw_entry in raw_entries:
        condition = raw_entry["condition"]
        condition_dir = cache_dir / condition
        if not condition_dir.is_dir():
            raise SensorPrepareError(
                f"Dossier de condition absent après conversion : {condition}"
            )
        sample_files = sorted(condition_dir.glob("sample_*.mat"))
        if not sample_files:
            raise SensorPrepareError(
                f"Aucun spécimen exporté pour la condition {condition}."
            )
        samples: list[dict[str, Any]] = []
        for sample_path in sample_files:
            stem = sample_path.stem
            suffix = stem.removeprefix("sample_")
            try:
                specimen = int(suffix)
            except ValueError as exc:
                raise SensorPrepareError(
                    f"Nom de spécimen invalide : {sample_path.name}"
                ) from exc
            run = load_ae_run_file(
                sample_path,
                condition=condition,
                specimen=specimen,
                feature_names=feature_names,
            )
            samples.append(
                {
                    "specimen": specimen,
                    "path": sample_path.relative_to(cache_dir).as_posix(),
                    "windows": int(run.features.shape[0]),
                    "time_cycle_min": float(run.time_cycle[0]),
                    "time_cycle_max": float(run.time_cycle[-1]),
                    "sha256": sha256_file(sample_path),
                }
            )
        samples.sort(key=lambda item: item["specimen"])
        conditions[condition] = {
            "lw": raw_entry["lw"],
            "interval": raw_entry["interval"],
            "source_filename": raw_entry["filename"],
            "source_sha256": raw_entry["sha256"],
            "source_bytes": raw_entry["bytes"],
            "samples": samples,
        }

    extra_dirs = sorted(
        path.name
        for path in cache_dir.iterdir()
        if path.is_dir()
        and path.name not in conditions
        and list(path.glob("sample_*.mat"))
    )
    source_conditions = set(source_by_condition)
    for condition in conditions:
        if condition not in source_conditions:
            raise SensorPrepareError(
                f"Condition inattendue dans le cache : {condition}"
            )
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "converter": "ml/prefect/temporal/matlab/export_ae_features.m",
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "source_directory": raw_dir.name,
        "conditions": conditions,
        "ignored_cache_dirs": extra_dirs,
    }


def prepare_ae_features(
    raw_dir: str | Path,
    processed_dir: str | Path,
    *,
    matlab: str = "matlab",
    dry_run: bool = False,
    force: bool = False,
    runner: Callable[..., Any] | None = None,
    matlab_timeout: int = MATLAB_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Convertit les tables AE Features brutes vers un cache standardisé.

    - ``dry_run=True`` : décrit le plan sans écrire ni lancer MATLAB.
    - cache déjà valide et ``force=False`` : ne fait rien (``up_to_date``).
    - ``force=True`` : relance la conversion et remplace le cache.
    """
    raw_path = Path(raw_dir).expanduser().resolve()
    processed_path = Path(processed_dir).expanduser().resolve()
    cache_dir = ae_cache_dir(processed_path)
    try:
        raw_entries = discover_ae_feature_files(raw_path)
    except SensorDataError as exc:
        raise SensorPrepareError(str(exc)) from exc
    if not raw_entries:
        raise SensorPrepareError(
            f"Aucun fichier Features_*.mat trouvé dans {raw_path}."
        )
    condition_names = sorted(entry["condition"] for entry in raw_entries)
    duplicates = sorted(
        name
        for name in set(condition_names)
        if condition_names.count(name) > 1
    )
    if duplicates:
        raise SensorPrepareError(
            "Conditions dupliquées dans le dossier source : "
            + ", ".join(duplicates)
        )
    existing_cache = (cache_dir / "manifest.json").is_file()
    plan = {
        "raw_dir": raw_path,
        "cache_dir": cache_dir,
        "processed_dir": processed_path,
        "conditions": condition_names,
        "raw_files": [
            {
                "filename": entry["filename"],
                "condition": entry["condition"],
                "bytes": entry["bytes"],
                "format": entry["format"],
            }
            for entry in raw_entries
        ],
        "existing_cache": existing_cache,
        "force": force,
        "dry_run": dry_run,
    }
    if dry_run:
        return {"status": "dry_run", **plan}

    if existing_cache and not force:
        try:
            cache_validation = _validate_cache(processed_path)
        except SensorDataError as exc:
            raise SensorPrepareError(
                f"Cache AE existant invalide ({exc}). Relancez avec --force."
            ) from exc
        return {
            "status": "up_to_date",
            "converted": False,
            "cache_dir": cache_dir,
            "manifest": cache_validation["manifest"],
            "validation": cache_validation["validation"],
            "conditions": condition_names,
        }

    if runner is None:
        matlab_executable = _resolve_matlab(matlab, required=True)
        assert matlab_executable is not None
    else:
        matlab_executable = matlab
    command = _build_matlab_command(matlab_executable, raw_path, cache_dir)
    timeout = int(matlab_timeout)
    if timeout < 1:
        raise SensorPrepareError("matlab_timeout doit être >= 1 seconde.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = (runner or _default_runner)(command, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        raise SensorPrepareError(f"Échec du lancement MATLAB : {exc}") from exc
    returncode = int(getattr(result, "returncode", 1))
    stdout = str(getattr(result, "stdout", "") or "")
    stderr = str(getattr(result, "stderr", "") or "")
    if returncode != 0:
        detail = (stderr or stdout).strip()
        if len(detail) > 1200:
            detail = detail[-1200:]
        raise SensorPrepareError(
            f"Le convertisseur MATLAB a échoué (code {returncode})."
            + (f"\n{detail}" if detail else "")
        )

    for entry in raw_entries:
        entry["sha256"] = sha256_file(entry["path"])
    try:
        manifest = _build_manifest(
            raw_dir=raw_path, cache_dir=cache_dir, raw_entries=raw_entries
        )
    except (SensorDataError, SensorPrepareError, OSError) as exc:
        raise SensorPrepareError(
            f"Cache AE produit par MATLAB invalide : {exc}"
        ) from exc
    manifest_path = atomic_write_json(cache_dir / "manifest.json", manifest)
    validation = validate_ae_runs(list(iter_ae_runs(processed_path)))
    if not validation["is_valid"]:
        raise SensorPrepareError(
            "Validation du cache AE échouée : "
            + " ; ".join(validation["errors"][:3])
        )
    return {
        "status": "converted",
        "converted": True,
        "cache_dir": cache_dir,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "validation": validation,
        "conditions": condition_names,
        "stdout_tail": stdout.strip()[-600:],
    }


def format_prepare_result(result: dict[str, Any]) -> str:
    lines: list[str] = []
    status = result.get("status")
    lines.append("=" * 68)
    lines.append("PRÉPARATION CACHE AE FEATURES")
    lines.append("=" * 68)
    if status == "dry_run":
        lines.append("Mode --dry-run : aucun fichier écrit, MATLAB non lancé.")
        lines.append(f"Source   : {result['raw_dir']}")
        lines.append(f"Cache    : {result['cache_dir']}")
        lines.append(
            f"Conditions ({len(result['conditions'])}) : "
            + ", ".join(result["conditions"])
        )
        for entry in result["raw_files"]:
            lines.append(
                f"  - {entry['filename']} | {entry['bytes']} octets | "
                f"{entry['format']}"
            )
        lines.append(
            "Cache existant : "
            + ("oui (utiliser --force pour reconvertir)" if result["existing_cache"] else "non")
        )
        return "\n".join(lines)
    if status == "up_to_date":
        validation = result["validation"]
        stats = validation["stats"]
        lines.append("Cache AE déjà valide : conversion ignorée (--force pour reconvertir).")
        lines.append(f"Cache : {result['cache_dir']}")
        lines.append(
            f"Runs : {stats['runs']} | conditions : {stats['conditions']} | "
            f"fenêtres : {stats['windows']} | features : {stats['features']}"
        )
        return "\n".join(lines)
    validation = result["validation"]
    stats = validation["stats"]
    lines.append("Conversion MATLAB terminée et cache validé.")
    lines.append(f"Cache   : {result['cache_dir']}")
    lines.append(f"Manifest : {result['manifest_path']}")
    lines.append(
        f"Runs : {stats['runs']} | conditions : {stats['conditions']} | "
        f"fenêtres : {stats['windows']} | features : {stats['features']}"
    )
    if result.get("stdout_tail"):
        lines.append("Sortie MATLAB (fin) :")
        for line in str(result["stdout_tail"]).splitlines()[-5:]:
            lines.append(f"  {line}")
    return "\n".join(lines)
