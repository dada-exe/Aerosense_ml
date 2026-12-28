"""Déploiements Prefect des flux vision AeroSense.

Le serveur Prefect conteneurisé ne connaît un flux que lorsqu'un déploiement
a été enregistré. Ce module publie de façon idempotente les déploiements des
flux vision dans le serveur configuré par ``PREFECT_API_URL`` :

- ``vision-training-plan`` : planification YOLO sans entraînement
  (``execute=False``) ;
- ``vision-preprocessing-audit`` : pipeline vision d'analyse sans
  matérialisation de dataset (``skip_build=True``).

Le worker conteneurisé appelle ``python main.py deployments register`` à son
démarrage ; la commande est également utilisable manuellement. Sans paquet
``prefect`` installé ou sans serveur joignable, la commande échoue proprement
avec un message explicite. Les déploiements utilisent le code monté dans
``/app`` (stockage local Prefect) partagé par le worker.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

DEFAULT_WORK_POOL = "default-agent-pool"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]

DEPLOYMENT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "vision-training-plan",
        "flow_name": "aerosense-vision-training",
        "entrypoint": (
            "ml/prefect/flows/vision_training_flow.py:"
            "vision_training_flow"
        ),
        "description": (
            "Planification YOLO sans entraînement (execute=false). "
            "Relancer avec execute=true pour entraîner sur un worker équipé."
        ),
        "parameters": {"execute": False},
        "tags": ["aerosense", "vision", "training", "plan"],
    },
    {
        "name": "vision-preprocessing-audit",
        "flow_name": "aerosense-vision-preprocessing",
        "entrypoint": (
            "ml/prefect/flows/vision_preprocessing_flow.py:"
            "vision_preprocessing_flow"
        ),
        "description": (
            "Validation, audit, groupes physiques et manifeste de split sans "
            "construction de dataset (skip_build=true)."
        ),
        "parameters": {"skip_build": True, "build_dry_run": False},
        "tags": ["aerosense", "vision", "preprocessing", "audit"],
    },
)


class DeploymentError(RuntimeError):
    """Erreur de configuration ou d'enregistrement d'un déploiement."""


def _resolve_root(root: str | Path | None) -> Path:
    if root is not None and str(root).strip():
        return Path(root).expanduser().resolve()
    configured = os.environ.get("AEROSENSE_ROOT", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return DEFAULT_REPO_ROOT


def deployment_specs(
    repo_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Retourne une copie des spécifications avec chemins validés."""
    root = _resolve_root(repo_root)
    specs: list[dict[str, Any]] = []
    for raw in DEPLOYMENT_SPECS:
        entrypoint = str(raw["entrypoint"])
        file_part, _, function_part = entrypoint.partition(":")
        if not file_part or not function_part:
            raise DeploymentError(
                f"Point d'entrée Prefect invalide : {entrypoint!r}."
            )
        source_path = root / file_part
        if not source_path.is_file():
            raise DeploymentError(
                f"Fichier de flux introuvable : {source_path}."
            )
        specs.append(
            {
                "name": str(raw["name"]),
                "flow_name": str(raw["flow_name"]),
                "entrypoint": entrypoint,
                "description": str(raw["description"]),
                "parameters": dict(raw.get("parameters") or {}),
                "tags": list(raw.get("tags") or []),
                "repo_root": str(root),
            }
        )
    return specs


def _default_flow_loader() -> Callable[..., Any]:
    try:
        from prefect import flow as prefect_flow
    except Exception as exc:  # pragma: no cover - dépend de l'environnement
        raise DeploymentError(
            "Paquet Python prefect non installé : impossible d'enregistrer "
            "les déploiements."
        ) from exc
    loader = getattr(prefect_flow, "from_source", None)
    if loader is None:
        raise DeploymentError(
            "Version de Prefect incompatible : flow.from_source est absent."
        )
    return loader


def register_deployments(
    *,
    repo_root: str | Path | None = None,
    work_pool_name: str = DEFAULT_WORK_POOL,
    flow_loader: Callable[..., Any] | None = None,
    specs: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Crée ou met à jour les déploiements sur le serveur Prefect.

    ``flow_loader`` est injectable pour les tests ; par défaut il s'agit de
    ``prefect.flow.from_source``. Retourne un résumé sérialisable par
    déploiement.
    """
    pool = str(work_pool_name or "").strip()
    if not pool:
        raise DeploymentError("Le nom du work pool ne peut pas être vide.")
    root = _resolve_root(repo_root)
    selected = list(specs) if specs is not None else deployment_specs(root)
    loader = flow_loader or _default_flow_loader()
    results: list[dict[str, Any]] = []
    for spec in selected:
        name = str(spec.get("name") or "").strip()
        entrypoint = str(spec.get("entrypoint") or "").strip()
        if not name or not entrypoint:
            raise DeploymentError(
                "Spécification de déploiement incomplète (name/entrypoint)."
            )
        parameters = dict(spec.get("parameters") or {})
        tags = list(spec.get("tags") or [])
        try:
            flow_object = loader(
                source=str(root), entrypoint=entrypoint
            )
        except DeploymentError:
            raise
        except Exception as exc:
            raise DeploymentError(
                f"Chargement du flux {entrypoint} impossible : "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        deploy = getattr(flow_object, "deploy", None)
        if deploy is None:
            raise DeploymentError(
                f"Le flux chargé pour {name} n'expose pas deploy()."
            )
        try:
            deployment_id = deploy(
                name=name,
                work_pool_name=pool,
                build=False,
                push=False,
                image=None,
                parameters=parameters,
                description=str(spec.get("description") or ""),
                tags=tags,
                print_next_steps=False,
                ignore_warnings=True,
            )
        except DeploymentError:
            raise
        except Exception as exc:
            raise DeploymentError(
                f"Enregistrement du déploiement {name} impossible : "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        results.append(
            {
                "name": name,
                "flow_name": str(spec.get("flow_name") or ""),
                "entrypoint": entrypoint,
                "work_pool_name": pool,
                "repo_root": str(root),
                "parameters": parameters,
                "tags": tags,
                "deployment_id": (
                    str(deployment_id)
                    if deployment_id is not None
                    else None
                ),
            }
        )
    return results


def format_deployment_specs(
    specs: Sequence[Mapping[str, Any]],
    *,
    work_pool_name: str = DEFAULT_WORK_POOL,
    dry_run: bool = False,
) -> str:
    """Rendu texte de la liste des déploiements (ou simulation)."""
    lines = [
        "=" * 78,
        "DÉPLOIEMENTS PREFECT - AEROSENSE ML",
        "=" * 78,
        f"Work pool : {work_pool_name}",
        "Mode      : simulation (--dry-run)" if dry_run else "Mode      : réel",
        "",
    ]
    if not specs:
        lines.append("Aucun déploiement configuré.")
        return "\n".join(lines)
    for spec in specs:
        lines.append(f"- {spec.get('name')} ({spec.get('flow_name')})")
        lines.append(f"    point d'entrée : {spec.get('entrypoint')}")
        parameters = spec.get("parameters") or {}
        if parameters:
            rendered = ", ".join(
                f"{key}={value!r}" for key, value in parameters.items()
            )
            lines.append(f"    paramètres     : {rendered}")
        tags = spec.get("tags") or []
        if tags:
            lines.append(f"    tags           : {', '.join(tags)}")
        repository = spec.get("repo_root")
        if repository:
            lines.append(f"    code source    : {repository}")
    return "\n".join(lines)


def format_deployment_results(
    results: Sequence[Mapping[str, Any]],
) -> str:
    """Rendu texte après enregistrement sur le serveur Prefect."""
    lines = [
        "=" * 78,
        "DÉPLOIEMENTS PREFECT ENREGISTRÉS - AEROSENSE ML",
        "=" * 78,
        f"Work pool : {results[0].get('work_pool_name') if results else '-'}",
        f"Nombre    : {len(results)}",
        "",
    ]
    for item in results:
        lines.append(
            f"- {item.get('flow_name')}/{item.get('name')} "
            f"| pool={item.get('work_pool_name')} "
            f"| id={item.get('deployment_id')}"
        )
        lines.append(f"    point d'entrée : {item.get('entrypoint')}")
        lines.append(f"    code source    : {item.get('repo_root')}")
    return "\n".join(lines)


__all__ = [
    "DEFAULT_REPO_ROOT",
    "DEFAULT_WORK_POOL",
    "DEPLOYMENT_SPECS",
    "DeploymentError",
    "deployment_specs",
    "format_deployment_results",
    "format_deployment_specs",
    "register_deployments",
]
