"""Configuration, planification et lancement paramétrés de l'entraînement YOLO.

Le module centralise les hyperparamètres lus dans ``params.yaml`` (section
``training``), la résolution des chemins, la prédiction du dossier de sortie
et la reprise d'entraînement depuis un checkpoint ``last.pt``.

Le lancement réel importe ``ultralytics`` et ``torch`` uniquement dans
:func:`execute_training` ; la planification et les tests peuvent donc être
exécutés sans GPU ni entraînement effectif.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from ml.prefect.vision.params import PipelineParams

BOOL_KEYS = (
    "deterministic",
    "amp",
    "cache",
    "pretrained",
    "plots",
    "save",
    "verbose",
    "exist_ok",
    "resume",
)


class TrainingError(RuntimeError):
    """Erreur de configuration, de planification ou d'entraînement YOLO."""


@dataclass(frozen=True)
class TrainingConfig:
    data_yaml: Path
    model: str
    epochs: int
    imgsz: int
    batch: int
    device: str | int
    workers: int
    patience: int
    seed: int
    deterministic: bool
    amp: bool
    cache: bool
    optimizer: str
    pretrained: bool
    plots: bool
    save: bool
    save_period: int
    verbose: bool
    project: Path
    name: str
    exist_ok: bool
    resume: bool
    resume_checkpoint: Path | None = None


@dataclass(frozen=True)
class TrainingPlan:
    config: TrainingConfig
    run_dir: Path
    resume_checkpoint: Path | None
    resumed: bool
    warnings: tuple[str, ...] = ()


def _resolve_override_path(value: str | Path, cwd: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = cwd / path
    return path.resolve()


def validate_training_config(config: TrainingConfig) -> list[str]:
    """Retourne les erreurs de cohérence de la configuration."""
    errors: list[str] = []
    if not isinstance(config.data_yaml, Path):
        errors.append("training.data est obligatoire.")
    if not isinstance(config.project, Path):
        errors.append("training.project est obligatoire.")
    for key in ("model", "optimizer"):
        value = getattr(config, key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"training.{key} doit être un texte non vide.")
    if not isinstance(config.name, str) or not config.name.strip():
        errors.append("training.name doit être un texte non vide.")
    elif (
        "/" in config.name
        or "\\" in config.name
        or config.name.strip() in {".", ".."}
    ):
        errors.append(
            "training.name ne doit pas contenir de séparateur de chemin ni '..'."
        )

    device = config.device
    if isinstance(device, bool) or not isinstance(device, (str, int)):
        errors.append("training.device doit être un texte ou un entier.")
    elif isinstance(device, str) and not device.strip():
        errors.append("training.device ne peut pas être vide.")
    elif isinstance(device, int) and device < -1:
        errors.append("training.device doit être >= -1.")

    def check_int(name: str, minimum: int) -> None:
        value = getattr(config, name)
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < minimum
        ):
            errors.append(f"training.{name} doit être un entier >= {minimum}.")

    check_int("epochs", 1)
    check_int("imgsz", 32)
    check_int("batch", 1)
    check_int("workers", 0)
    check_int("patience", 0)
    check_int("save_period", -1)
    if not isinstance(config.seed, int) or isinstance(config.seed, bool):
        errors.append("training.seed doit être un entier.")

    for key in BOOL_KEYS:
        if not isinstance(getattr(config, key), bool):
            errors.append(f"training.{key} doit être un booléen.")

    if config.resume_checkpoint is not None:
        if not isinstance(config.resume_checkpoint, Path):
            errors.append(
                "training.resume_checkpoint doit être un chemin ou null."
            )
        elif not config.resume:
            errors.append(
                "training.resume_checkpoint exige training.resume=true."
            )
    return errors


def training_config_from_params(
    params: PipelineParams,
    *,
    overrides: Mapping[str, Any] | None = None,
    cwd: str | Path | None = None,
) -> TrainingConfig:
    """Construit la configuration d'entraînement depuis ``params.training``.

    Les valeurs non nulles de ``overrides`` (options CLI) ont priorité sur
    ``params.yaml``. Les chemins surchargés sont résolus depuis ``cwd``.
    """
    base = Path(cwd).expanduser().resolve() if cwd else Path.cwd().resolve()
    raw_overrides = {
        key: value
        for key, value in dict(overrides or {}).items()
        if value is not None
    }

    def pick(key: str) -> Any:
        if key in raw_overrides:
            return raw_overrides[key]
        return params.value(f"training.{key}")

    def pick_path(key: str, *, optional: bool = False) -> Path | None:
        if key in raw_overrides:
            return _resolve_override_path(raw_overrides[key], base)
        resolved = params.path(f"training.{key}")
        if resolved is None and not optional:
            raise TrainingError(f"training.{key} est obligatoire.")
        return resolved

    config = TrainingConfig(
        data_yaml=pick_path("data"),  # type: ignore[arg-type]
        model=pick("model"),
        epochs=pick("epochs"),
        imgsz=pick("imgsz"),
        batch=pick("batch"),
        device=pick("device"),
        workers=pick("workers"),
        patience=pick("patience"),
        seed=pick("seed"),
        deterministic=pick("deterministic"),
        amp=pick("amp"),
        cache=pick("cache"),
        optimizer=pick("optimizer"),
        pretrained=pick("pretrained"),
        plots=pick("plots"),
        save=pick("save"),
        save_period=pick("save_period"),
        verbose=pick("verbose"),
        project=pick_path("project"),  # type: ignore[arg-type]
        name=pick("name"),
        exist_ok=pick("exist_ok"),
        resume=pick("resume"),
        resume_checkpoint=pick_path("resume_checkpoint", optional=True),
    )
    errors = validate_training_config(config)
    if errors:
        details = "\n".join(f"  - {error}" for error in errors)
        raise TrainingError(f"Configuration d'entraînement invalide :\n{details}")
    return config


def next_run_directory(project: str | Path, name: str) -> Path:
    """Prédit le dossier de run Ultralytics (suffixes ``-2``, ``-3``, ...)."""
    project_path = Path(project).expanduser()
    candidate = project_path / name
    if not candidate.exists():
        return candidate
    if not candidate.is_dir():
        raise TrainingError(
            f"Chemin de run existant mais ce n'est pas un dossier : {candidate}"
        )
    for index in range(2, 10000):
        alternative = project_path / f"{name}-{index}"
        if not alternative.exists():
            return alternative
        if not alternative.is_dir():
            raise TrainingError(
                "Chemin de run existant mais ce n'est pas un dossier : "
                f"{alternative}"
            )
    raise TrainingError(
        f"Impossible de trouver un nom de run disponible pour {candidate}."
    )


def plan_training(
    params: PipelineParams,
    *,
    overrides: Mapping[str, Any] | None = None,
    cwd: str | Path | None = None,
) -> TrainingPlan:
    """Valide les entrées et calcule le plan d'entraînement sans lancer YOLO."""
    config = training_config_from_params(params, overrides=overrides, cwd=cwd)
    assert isinstance(config.data_yaml, Path)
    assert isinstance(config.project, Path)

    if not config.data_yaml.is_file():
        raise TrainingError(f"Fichier data.yaml introuvable : {config.data_yaml}")
    if config.project.exists() and not config.project.is_dir():
        raise TrainingError(
            f"Le projet d'entraînement n'est pas un dossier : {config.project}"
        )

    if config.resume:
        checkpoint = (
            config.resume_checkpoint
            if config.resume_checkpoint is not None
            else config.project / config.name / "weights" / "last.pt"
        )
        checkpoint = checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            raise TrainingError(
                f"Checkpoint de reprise introuvable : {checkpoint}"
            )
        run_dir = (
            checkpoint.parent.parent
            if checkpoint.parent.name == "weights"
            else checkpoint.parent
        )
        return TrainingPlan(
            config=config,
            run_dir=run_dir.resolve(),
            resume_checkpoint=checkpoint,
            resumed=True,
            warnings=(),
        )

    warnings: list[str] = []
    if config.exist_ok:
        run_dir = config.project / config.name
        if run_dir.exists():
            if not run_dir.is_dir():
                raise TrainingError(
                    f"Chemin de run existant mais ce n'est pas un dossier : "
                    f"{run_dir}"
                )
            warnings.append(
                "exist_ok=true : le dossier de run existe déjà et sera réutilisé."
            )
    else:
        run_dir = next_run_directory(config.project, config.name)
    return TrainingPlan(
        config=config,
        run_dir=run_dir.resolve(),
        resume_checkpoint=None,
        resumed=False,
        warnings=tuple(warnings),
    )


def build_train_kwargs(config: TrainingConfig) -> dict[str, Any]:
    """Arguments transmis à ``YOLO(...).train(...)`` pour un nouvel essai."""
    return {
        "data": str(config.data_yaml),
        "epochs": config.epochs,
        "imgsz": config.imgsz,
        "batch": config.batch,
        "device": config.device,
        "workers": config.workers,
        "patience": config.patience,
        "pretrained": config.pretrained,
        "optimizer": config.optimizer,
        "seed": config.seed,
        "deterministic": config.deterministic,
        "amp": config.amp,
        "cache": config.cache,
        "project": str(config.project),
        "name": config.name,
        "exist_ok": config.exist_ok,
        "plots": config.plots,
        "save": config.save,
        "save_period": config.save_period,
        "verbose": config.verbose,
    }


def _run_ultralytics(plan: TrainingPlan) -> Path:
    try:
        from ultralytics import YOLO
    except Exception as exc:  # pragma: no cover - dépend de l'environnement
        raise TrainingError(
            f"Le paquet ultralytics est requis pour l'entraînement : {exc}"
        ) from exc

    try:
        if plan.resumed:
            assert plan.resume_checkpoint is not None
            model = YOLO(str(plan.resume_checkpoint))
            model.train(resume=True)
        else:
            model = YOLO(plan.config.model)
            model.train(**build_train_kwargs(plan.config))
    except Exception as exc:
        raise TrainingError(
            f"Échec de l'entraînement YOLO : {type(exc).__name__}: {exc}"
        ) from exc

    trainer = getattr(model, "trainer", None)
    save_dir = getattr(trainer, "save_dir", None)
    if save_dir:
        return Path(save_dir).expanduser().resolve()
    return plan.run_dir


def execute_training(
    plan: TrainingPlan,
    *,
    trainer: Callable[[TrainingPlan], str | Path | None] | None = None,
) -> Path:
    """Exécute un plan d'entraînement et retourne le dossier du run produit.

    ``trainer`` permet d'injecter un faux entraîneur dans les tests sans
    importer Ultralytics ni lancer de calcul GPU.
    """
    config = plan.config
    assert isinstance(config.data_yaml, Path)
    if not config.data_yaml.is_file():
        raise TrainingError(f"Fichier data.yaml introuvable : {config.data_yaml}")
    if plan.resumed:
        if plan.resume_checkpoint is None or not plan.resume_checkpoint.is_file():
            raise TrainingError(
                "Checkpoint de reprise introuvable : "
                f"{plan.resume_checkpoint}"
            )

    if trainer is not None:
        try:
            result = trainer(plan)
        except TrainingError:
            raise
        except Exception as exc:
            raise TrainingError(
                f"Échec de l'entraînement : {type(exc).__name__}: {exc}"
            ) from exc
        if result is None:
            run_dir = plan.run_dir
        elif isinstance(result, (str, Path)):
            run_dir = Path(result).expanduser()
        else:
            raise TrainingError(
                "L'entraîneur injecté doit retourner un chemin, None ou lever."
            )
    else:
        run_dir = _run_ultralytics(plan)

    resolved = Path(run_dir).expanduser().resolve()
    if not resolved.is_dir():
        raise TrainingError(
            f"Dossier de run introuvable après entraînement : {resolved}"
        )
    return resolved


def format_training_plan(plan: TrainingPlan) -> str:
    """Rendu texte lisible du plan d'entraînement."""
    config = plan.config
    lines = [
        "=" * 68,
        "ENTRAÎNEMENT YOLO - AEROSENSE ML",
        "=" * 68,
        f"Mode           : {'reprise' if plan.resumed else 'nouvel entraînement'}",
        f"Dataset        : {config.data_yaml}",
        f"Modèle         : {config.model}",
        f"Dossier cible  : {plan.run_dir}",
    ]
    if plan.resume_checkpoint is not None:
        lines.append(f"Checkpoint     : {plan.resume_checkpoint}")
    lines.extend(
        [
            f"Époques        : {config.epochs}",
            f"Image          : {config.imgsz} x {config.imgsz}",
            f"Batch          : {config.batch}",
            f"Device         : {config.device}",
            f"Workers        : {config.workers}",
            f"Patience       : {config.patience}",
            f"Seed           : {config.seed}",
            f"Optimiseur     : {config.optimizer}",
            f"Deterministe   : {config.deterministic}",
            f"AMP            : {config.amp}",
            f"Cache          : {config.cache}",
            f"Projet         : {config.project}",
            f"Nom            : {config.name}",
            f"exist_ok       : {config.exist_ok}",
            f"Sauvegarde     : {config.save} (période {config.save_period})",
            f"Suivi          : automatique après --execute (JSON local + MLflow optionnel)",
        ]
    )
    for warning in plan.warnings:
        lines.append(f"AVERTISSEMENT  : {warning}")
    return "\n".join(lines)


__all__ = [
    "TrainingConfig",
    "TrainingError",
    "TrainingPlan",
    "build_train_kwargs",
    "execute_training",
    "format_training_plan",
    "next_run_directory",
    "plan_training",
    "training_config_from_params",
    "validate_training_config",
]
