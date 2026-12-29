"""Registre local des versions de modèle YOLO déployées et retour arrière.

Le registre vit dans ``storage/model_registry`` par défaut (ou dans
``MODEL_REGISTRY_DIR``) :

- ``registry.json`` décrit les versions, la version active et l'historique
  des déploiements et retours arrière ;
- ``versions/vN/model.pt`` contient une copie immuable des poids déployés.

Déployer copie les poids sans modifier le run source ni ``params.yaml``. Le
backend Django lit la version active du registre en priorité et retombe sur
``inference.model`` de ``params.yaml`` si le registre est absent ou invalide.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

SCHEMA_VERSION = "1.0"
REGISTRY_FILENAME = "registry.json"
VERSIONS_DIRNAME = "versions"
VERSION_PATTERN = re.compile(r"^v([1-9][0-9]*)$")
ACTION_DEPLOY = "deploy"
ACTION_ROLLBACK = "rollback"


class ModelRegistryError(RuntimeError):
    """Erreur de lecture, d'écriture ou de cohérence du registre de modèles."""


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_root(root: str | Path | None) -> Path:
    return Path(root if root is not None else Path.cwd()).expanduser().resolve()


def resolve_registry_dir(
    root: str | Path | None = None,
    registry_dir: str | Path | None = None,
) -> Path:
    """Résout le dossier du registre (argument > ``MODEL_REGISTRY_DIR`` > défaut)."""
    base = _resolve_root(root)
    configured: str | Path | None = registry_dir
    if configured is None or not str(configured).strip():
        env_value = os.environ.get("MODEL_REGISTRY_DIR", "").strip()
        configured = env_value or None
    if configured is None:
        return (base / "storage" / "model_registry").resolve()
    path = Path(configured).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _empty_registry() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_at": None,
        "active_version": None,
        "versions": [],
        "history": [],
    }


def _validate_registry_data(data: Any, *, source: str) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise ModelRegistryError(
            f"Registre de modèles invalide ({source}) : objet JSON attendu."
        )
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ModelRegistryError(
            f"Registre de modèles invalide ({source}) : schema_version "
            f"doit valoir {SCHEMA_VERSION!r}."
        )
    versions = data.get("versions")
    history = data.get("history")
    active = data.get("active_version")
    if not isinstance(versions, list):
        raise ModelRegistryError(
            f"Registre de modèles invalide ({source}) : 'versions' doit "
            "être une liste."
        )
    if not isinstance(history, list):
        raise ModelRegistryError(
            f"Registre de modèles invalide ({source}) : 'history' doit "
            "être une liste."
        )
    seen: set[str] = set()
    for index, item in enumerate(versions):
        where = f"versions[{index}]"
        if not isinstance(item, Mapping):
            raise ModelRegistryError(
                f"Registre de modèles invalide ({source}) : {where} doit "
                "être un objet."
            )
        version = item.get("version")
        if not isinstance(version, str) or not VERSION_PATTERN.match(version):
            raise ModelRegistryError(
                f"Registre de modèles invalide ({source}) : identifiant de "
                f"version invalide dans {where}."
            )
        if version in seen:
            raise ModelRegistryError(
                f"Registre de modèles invalide ({source}) : version "
                f"dupliquée {version}."
            )
        seen.add(version)
        for key in ("name", "created_at", "weights_file", "sha256"):
            value = item.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ModelRegistryError(
                    f"Registre de modèles invalide ({source}) : {where}.{key} "
                    "doit être un texte non vide."
                )
        size = item.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ModelRegistryError(
                f"Registre de modèles invalide ({source}) : "
                f"{where}.size_bytes doit être un entier >= 1."
            )
        weights_file = str(item["weights_file"]).replace("\\", "/")
        parts = Path(weights_file).parts
        if weights_file.startswith("/") or ".." in parts or ":" in weights_file:
            raise ModelRegistryError(
                f"Registre de modèles invalide ({source}) : "
                f"{where}.weights_file doit rester relatif au registre."
            )
        classes = item.get("classes", [])
        if not isinstance(classes, list) or any(
            not isinstance(name, str) for name in classes
        ):
            raise ModelRegistryError(
                f"Registre de modèles invalide ({source}) : "
                f"{where}.classes doit être une liste de textes."
            )
    if active is not None:
        if not isinstance(active, str) or active not in seen:
            raise ModelRegistryError(
                f"Registre de modèles invalide ({source}) : active_version "
                "ne référence aucune version connue."
            )
    for index, entry in enumerate(history):
        where = f"history[{index}]"
        if not isinstance(entry, Mapping):
            raise ModelRegistryError(
                f"Registre de modèles invalide ({source}) : {where} doit "
                "être un objet."
            )
        if entry.get("action") not in {ACTION_DEPLOY, ACTION_ROLLBACK}:
            raise ModelRegistryError(
                f"Registre de modèles invalide ({source}) : action inconnue "
                f"dans {where}."
            )
        if entry.get("version") not in seen:
            raise ModelRegistryError(
                f"Registre de modèles invalide ({source}) : version inconnue "
                f"dans {where}."
            )
        previous = entry.get("previous_version")
        if previous is not None and previous not in seen:
            raise ModelRegistryError(
                f"Registre de modèles invalide ({source}) : version "
                f"précédente inconnue dans {where}."
            )
        if not isinstance(entry.get("at"), str) or not entry["at"].strip():
            raise ModelRegistryError(
                f"Registre de modèles invalide ({source}) : date manquante "
                f"dans {where}."
            )
    return dict(data)


def load_registry(registry_dir: str | Path) -> dict[str, Any]:
    """Charge le registre JSON ; retourne un registre vide s'il n'existe pas."""
    directory = Path(registry_dir).expanduser().resolve()
    path = directory / REGISTRY_FILENAME
    if not path.is_file():
        return _empty_registry()
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ModelRegistryError(
            f"Impossible de lire le registre de modèles {path} : {exc}"
        ) from exc
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ModelRegistryError(
            f"Registre de modèles illisible ({path}) : JSON invalide "
            f"({exc.msg})."
        ) from exc
    return _validate_registry_data(data, source=str(path))


def _write_registry(registry_dir: Path, registry: Mapping[str, Any]) -> None:
    directory = Path(registry_dir).expanduser().resolve()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / REGISTRY_FILENAME
        temporary = directory / f".{REGISTRY_FILENAME}.{os.getpid()}.tmp"
        temporary.write_text(
            json.dumps(registry, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, target)
    except OSError as exc:
        raise ModelRegistryError(
            f"Impossible d'écrire le registre de modèles dans {directory} : {exc}"
        ) from exc


def _find_version(registry: Mapping[str, Any], version: str) -> dict[str, Any]:
    for item in registry.get("versions") or []:
        if item.get("version") == version:
            return dict(item)
    raise ModelRegistryError(f"Version de modèle inconnue : {version}")


def _version_file(registry_dir: Path, record: Mapping[str, Any]) -> Path:
    directory = Path(registry_dir).expanduser().resolve()
    candidate = (directory / str(record["weights_file"])).resolve()
    try:
        candidate.relative_to(directory)
    except ValueError:
        raise ModelRegistryError(
            "Chemin de poids hors du dossier du registre : "
            f"{record['weights_file']}"
        ) from None
    return candidate


def _verify_version_file(
    registry_dir: Path, record: Mapping[str, Any]
) -> Path:
    path = _version_file(registry_dir, record)
    version = record.get("version", "?")
    if not path.is_file():
        raise ModelRegistryError(
            f"Poids de la version {version} introuvables : {path}"
        )
    size = path.stat().st_size
    if size != int(record["size_bytes"]):
        raise ModelRegistryError(
            f"Poids modifiés pour la version {version} : taille {size} "
            f"au lieu de {record['size_bytes']}."
        )
    if _sha256_file(path) != record["sha256"]:
        raise ModelRegistryError(
            f"Empreinte SHA-256 invalide pour la version {version} : "
            f"{path}"
        )
    return path


def _read_classes(data_yaml: Path) -> list[str]:
    try:
        content = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return []
    if not isinstance(content, Mapping):
        return []
    names = content.get("names")
    if isinstance(names, Mapping):
        def key_order(key: Any) -> tuple[int, str]:
            try:
                return (0, f"{int(key):06d}")
            except (TypeError, ValueError):
                return (1, str(key))

        return [str(names[key]) for key in sorted(names, key=key_order)]
    if isinstance(names, list):
        return [str(item) for item in names]
    return []


def _dataset_metadata(
    root: Path, data_yaml: str | Path | None = None
) -> dict[str, Any] | None:
    candidate: Path | None = None
    if data_yaml is not None:
        candidate = Path(data_yaml).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
    else:
        params_path = root / "params.yaml"
        if params_path.is_file():
            try:
                content = yaml.safe_load(params_path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError):
                content = None
            if isinstance(content, Mapping):
                evaluation = content.get("evaluation")
                if isinstance(evaluation, Mapping):
                    raw = evaluation.get("data")
                    if isinstance(raw, str) and raw.strip():
                        candidate = Path(raw).expanduser()
                        if not candidate.is_absolute():
                            candidate = root / candidate
    if candidate is None:
        return None
    candidate = candidate.resolve()
    if not candidate.is_file():
        return None
    return {
        "data_yaml": _display_path(candidate, root),
        "sha256": _sha256_file(candidate),
    }


def _default_name(weights: Path) -> str:
    if weights.parent.name == "weights":
        run_name = weights.parent.parent.name
        if run_name:
            return f"{run_name}/{weights.name}"
    return weights.name


def _copy_version_file(source: Path, target: Path, expected_sha256: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=False)
    temporary = target.with_name(f".{target.name}.tmp")
    try:
        shutil.copyfile(source, temporary)
        copied_sha256 = _sha256_file(temporary)
        if copied_sha256 != expected_sha256:
            raise ModelRegistryError(
                "Les poids ont changé pendant la copie ; déploiement annulé."
            )
        os.replace(temporary, target)
    except Exception:
        for path in (temporary, target):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            target.parent.rmdir()
        except OSError:
            pass
        raise


def deploy_model(
    weights: str | Path,
    *,
    root: str | Path | None = None,
    registry_dir: str | Path | None = None,
    name: str | None = None,
    notes: str | None = None,
    data_yaml: str | Path | None = None,
) -> dict[str, Any]:
    """Copie les poids dans une version immuable et l'active.

    Si un poids avec la même empreinte SHA-256 est déjà enregistré, sa copie
    existante est réutilisée (réactivée si besoin) au lieu de dupliquer le
    fichier. Le run source n'est jamais modifié.
    """
    base = _resolve_root(root)
    registry_path = resolve_registry_dir(base, registry_dir)
    source = Path(weights).expanduser()
    if not source.is_absolute():
        source = base / source
    source = source.resolve()
    if not source.is_file():
        raise ModelRegistryError(f"Poids de modèle introuvables : {source}")
    if source.suffix.lower() != ".pt":
        raise ModelRegistryError(
            f"Poids de modèle au format inattendu (attendu .pt) : {source.name}"
        )
    size_bytes = source.stat().st_size
    if size_bytes < 1:
        raise ModelRegistryError(f"Poids de modèle vides : {source}")

    sha256 = _sha256_file(source)
    registry = load_registry(registry_path)
    previous = registry.get("active_version")
    existing = next(
        (
            dict(item)
            for item in registry["versions"]
            if item.get("sha256") == sha256
        ),
        None,
    )
    now = _utc_now()

    if existing is not None:
        version_id = str(existing["version"])
        # Vérifie toujours l'intégrité de la copie gérée, y compris quand la
        # version est déjà active, pour ne pas masquer des poids altérés.
        _verify_version_file(registry_path, existing)
        if previous == version_id:
            return {
                "action": ACTION_DEPLOY,
                "changed": False,
                "reused": True,
                "already_active": True,
                "version": existing,
                "previous_version": previous,
                "registry": registry,
                "registry_dir": registry_path,
            }
        registry["active_version"] = version_id
        registry["history"].append(
            {
                "at": now,
                "action": ACTION_DEPLOY,
                "version": version_id,
                "previous_version": previous,
                "reused": True,
            }
        )
        registry["updated_at"] = now
        _write_registry(registry_path, registry)
        return {
            "action": ACTION_DEPLOY,
            "changed": True,
            "reused": True,
            "already_active": False,
            "version": existing,
            "previous_version": previous,
            "registry": registry,
            "registry_dir": registry_path,
        }

    numbers = [
        int(match.group(1))
        for item in registry["versions"]
        if (match := VERSION_PATTERN.match(str(item["version"])))
    ]
    version_id = f"v{max(numbers, default=0) + 1}"
    weights_file = f"{VERSIONS_DIRNAME}/{version_id}/model.pt"
    target = registry_path / weights_file
    if target.parent.exists():
        raise ModelRegistryError(
            f"Dossier de version déjà présent sans entrée de registre : "
            f"{target.parent}"
        )

    dataset = _dataset_metadata(base, data_yaml)
    classes: list[str] = []
    if dataset is not None:
        data_path = base / dataset["data_yaml"]
        if not data_path.is_file():
            data_path = Path(dataset["data_yaml"])
        classes = _read_classes(data_path)

    display_name = (
        name.strip()
        if isinstance(name, str) and name.strip()
        else _default_name(source)
    )
    notes_text = str(notes).strip() if notes is not None else ""
    record = {
        "version": version_id,
        "name": display_name,
        "created_at": now,
        "source_path": _display_path(source, base),
        "weights_file": weights_file,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "classes": classes,
        "dataset": dataset,
        "notes": notes_text,
    }
    _copy_version_file(source, target, sha256)
    registry["versions"].append(record)
    registry["active_version"] = version_id
    registry["history"].append(
        {
            "at": now,
            "action": ACTION_DEPLOY,
            "version": version_id,
            "previous_version": previous,
        }
    )
    registry["updated_at"] = now
    try:
        _write_registry(registry_path, registry)
    except Exception:
        shutil.rmtree(target.parent, ignore_errors=True)
        raise
    return {
        "action": ACTION_DEPLOY,
        "changed": True,
        "reused": False,
        "already_active": False,
        "version": record,
        "previous_version": previous,
        "registry": registry,
        "registry_dir": registry_path,
    }


def active_model(
    *,
    root: str | Path | None = None,
    registry_dir: str | Path | None = None,
    verify: bool = True,
) -> dict[str, Any] | None:
    """Retourne la version active vérifiée, ou ``None`` si aucune version.

    Lève :class:`ModelRegistryError` si le registre est corrompu, si la
    version active est incohérente ou si les poids ont été altérés.
    """
    base = _resolve_root(root)
    registry_path = resolve_registry_dir(base, registry_dir)
    registry = load_registry(registry_path)
    version_id = registry.get("active_version")
    if not version_id:
        return None
    record = _find_version(registry, version_id)
    path = _version_file(registry_path, record)
    if verify:
        path = _verify_version_file(registry_path, record)
    elif not path.is_file():
        raise ModelRegistryError(
            f"Poids de la version active introuvables : {path}"
        )
    result = dict(record)
    result["file_path"] = path
    result["registry_dir"] = registry_path
    result["display_path"] = _display_path(path, base)
    return result


def rollback_model(
    *,
    root: str | Path | None = None,
    registry_dir: str | Path | None = None,
    to_version: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Réactive une version précédente sans supprimer les autres versions.

    Sans ``to_version``, la cible est la version active précédente enregistrée
    lors de la dernière transition (déploiement ou rollback), ce qui permet
    aussi de revenir en avant vers la version quittée. Les versions ne sont
    jamais supprimées.
    """
    base = _resolve_root(root)
    registry_path = resolve_registry_dir(base, registry_dir)
    registry = load_registry(registry_path)
    current = registry.get("active_version")
    versions = {
        str(item["version"]): item for item in registry.get("versions") or []
    }

    if to_version is not None:
        target_id = str(to_version).strip()
        if not VERSION_PATTERN.match(target_id):
            raise ModelRegistryError(
                f"Identifiant de version invalide : {to_version!r} "
                "(format attendu : v1, v2, ...)."
            )
        if target_id not in versions:
            raise ModelRegistryError(
                f"Version inconnue dans le registre : {target_id}"
            )
    else:
        target_id = None
        history = registry.get("history") or []
        if history:
            candidate = history[-1].get("previous_version")
            if isinstance(candidate, str) and candidate in versions:
                target_id = candidate
        if target_id is None:
            if current is None:
                raise ModelRegistryError(
                    "Aucune version active dans le registre ; utilisez "
                    "--to <version> pour en activer une."
                )
            raise ModelRegistryError(
                "Aucune version précédente disponible pour un retour arrière ; "
                "utilisez --to <version>."
            )

    target = versions[target_id]
    _verify_version_file(registry_path, target)
    if current == target_id:
        return {
            "action": ACTION_ROLLBACK,
            "changed": False,
            "would_change": False,
            "already_active": True,
            "dry_run": dry_run,
            "version": dict(target),
            "previous_version": current,
            "registry": registry,
            "registry_dir": registry_path,
        }

    if dry_run:
        return {
            "action": ACTION_ROLLBACK,
            "changed": False,
            "would_change": True,
            "already_active": False,
            "dry_run": True,
            "version": dict(target),
            "previous_version": current,
            "registry": registry,
            "registry_dir": registry_path,
        }

    now = _utc_now()
    registry["active_version"] = target_id
    registry["history"].append(
        {
            "at": now,
            "action": ACTION_ROLLBACK,
            "version": target_id,
            "previous_version": current,
        }
    )
    registry["updated_at"] = now
    _write_registry(registry_path, registry)
    return {
        "action": ACTION_ROLLBACK,
        "changed": True,
        "would_change": True,
        "already_active": False,
        "dry_run": False,
        "version": dict(target),
        "previous_version": current,
        "registry": registry,
        "registry_dir": registry_path,
    }


def _version_detail_lines(
    record: Mapping[str, Any],
    *,
    registry_dir: str | Path | None = None,
    display_path: str | None = None,
) -> list[str]:
    if display_path is None and registry_dir is not None:
        display_path = str(
            (Path(registry_dir).expanduser().resolve() / str(record["weights_file"]))
        )
    dataset = record.get("dataset")
    classes = record.get("classes") or []
    lines = [
        f"Version        : {record.get('version')}",
        f"Nom            : {record.get('name')}",
        f"Fichier        : {display_path or record.get('weights_file')}",
    ]
    if record.get("source_path"):
        lines.append(f"Source         : {record.get('source_path')}")
    lines.extend(
        [
            f"SHA-256        : {record.get('sha256')}",
            f"Taille         : {record.get('size_bytes')} octets",
            f"Créé le        : {record.get('created_at')}",
            f"Classes        : {', '.join(str(item) for item in classes) if classes else 'inconnues'}",
        ]
    )
    if isinstance(dataset, Mapping) and dataset.get("data_yaml"):
        lines.append(
            f"Dataset        : {dataset.get('data_yaml')} "
            f"(sha256={str(dataset.get('sha256') or '')[:16]}…)"
        )
    if record.get("notes"):
        lines.append(f"Notes          : {record.get('notes')}")
    return lines


def format_active_model(
    model: Mapping[str, Any] | None,
    *,
    registry_dir: str | Path | None = None,
) -> str:
    """Rendu texte du modèle actif du registre."""
    lines = [
        "=" * 68,
        "MODÈLE DÉPLOYÉ - AEROSENSE ML",
        "=" * 68,
    ]
    if model is None:
        location = f" ({registry_dir})" if registry_dir else ""
        lines.append(f"Aucune version active dans le registre{location}.")
        return "\n".join(lines)
    lines.extend(
        _version_detail_lines(
            model,
            registry_dir=registry_dir,
            display_path=str(
                model.get("display_path")
                or model.get("file_path")
                or ""
            )
            or None,
        )
    )
    return "\n".join(lines)


def format_registry(
    registry: Mapping[str, Any], *, registry_dir: str | Path | None = None
) -> str:
    """Rendu texte lisible du registre (versions et historique)."""
    lines = [
        "=" * 104,
        "REGISTRE DES MODÈLES DÉPLOYÉS - AEROSENSE ML",
        "=" * 104,
    ]
    if registry_dir is not None:
        lines.append(f"Registre       : {registry_dir}")
    active = registry.get("active_version")
    lines.append(f"Version active : {active or 'aucune'}")
    lines.append(f"Mis à jour     : {registry.get('updated_at') or 'n/a'}")
    versions = registry.get("versions") or []
    if not versions:
        lines.append("")
        lines.append("Aucune version déployée.")
        return "\n".join(lines)
    lines.append("")
    header = (
        f"{'VERSION':<8} {'ÉTAT':<9} {'NOM':<34} {'TAILLE':>10} "
        f"{'SHA-256':<12} {'CRÉÉE LE':<20}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for item in versions:
        name = str(item.get("name") or "")
        if len(name) > 32:
            name = name[:29] + "..."
        state = "active" if item.get("version") == active else "inactive"
        lines.append(
            f"{str(item.get('version')):<8} {state:<9} {name:<34} "
            f"{int(item.get('size_bytes') or 0):>10} "
            f"{str(item.get('sha256') or '')[:12]:<12} "
            f"{str(item.get('created_at') or ''):<20}"
        )
    lines.append("")
    lines.append(f"Total : {len(versions)} version(s).")
    history = registry.get("history") or []
    lines.append("Historique :")
    if not history:
        lines.append("  (aucun)")
    for entry in history[-10:]:
        previous = entry.get("previous_version") or "aucune"
        suffix = " (version réutilisée)" if entry.get("reused") else ""
        lines.append(
            f"  {entry.get('at')}  {str(entry.get('action')):<8} "
            f"{entry.get('version')} (précédente : {previous}){suffix}"
        )
    if len(history) > 10:
        lines.append(f"  ... {len(history) - 10} événement(s) plus ancien(s)")
    return "\n".join(lines)


def format_deploy_result(result: Mapping[str, Any]) -> str:
    """Rendu texte d'un déploiement de modèle."""
    lines = [
        "=" * 68,
        "DÉPLOIEMENT DE MODÈLE - AEROSENSE ML",
        "=" * 68,
    ]
    if result.get("already_active"):
        status = "déjà active (aucun changement)"
    elif result.get("reused"):
        status = "poids identiques à une version existante ; version réactivée"
    else:
        status = "nouvelle version copiée et activée"
    lines.append(f"Statut         : {status}")
    lines.append(
        f"Version précédente : {result.get('previous_version') or 'aucune'}"
    )
    lines.append("")
    record = result.get("version") or {}
    lines.extend(
        _version_detail_lines(
            record,
            registry_dir=result.get("registry_dir"),
        )
    )
    lines.append(f"Registre       : {result.get('registry_dir')}")
    return "\n".join(lines)


def format_rollback_result(result: Mapping[str, Any]) -> str:
    """Rendu texte d'un retour arrière ou de sa simulation."""
    lines = [
        "=" * 68,
        "ROLLBACK DE MODÈLE - AEROSENSE ML",
        "=" * 68,
    ]
    if result.get("already_active"):
        status = "aucun changement (version déjà active)"
    elif result.get("dry_run"):
        status = "simulation --dry-run (aucune modification)"
    else:
        status = "retour arrière effectué"
    lines.append(f"Statut         : {status}")
    lines.append(f"Version cible  : {result.get('version', {}).get('version')}")
    lines.append(
        f"Version quittée: {result.get('previous_version') or 'aucune'}"
    )
    lines.append("")
    lines.extend(
        _version_detail_lines(
            result.get("version") or {},
            registry_dir=result.get("registry_dir"),
        )
    )
    lines.append(f"Registre       : {result.get('registry_dir')}")
    return "\n".join(lines)


__all__ = [
    "ACTION_DEPLOY",
    "ACTION_ROLLBACK",
    "ModelRegistryError",
    "SCHEMA_VERSION",
    "active_model",
    "deploy_model",
    "format_active_model",
    "format_deploy_result",
    "format_registry",
    "format_rollback_result",
    "load_registry",
    "resolve_registry_dir",
    "rollback_model",
]
