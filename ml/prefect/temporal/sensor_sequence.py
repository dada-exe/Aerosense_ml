"""Modèles temporels AE : CNN 1D et GRU sur séquences de fenêtres.

La cible reste le proxy début/fin de vie de la baseline : pour chaque run, les
cycles sont normalisés par le dernier cycle observé, puis seules les fenêtres
``<= early_fraction`` et ``>= 1 - late_fraction`` sont conservées. Les fenêtres
consécutives d'une même phase sont découpées en séquences de longueur fixe.

Protocole sans fuite :

- séparation par spécimen (même découpage que la baseline) ;
- ``RobustScaler`` ajusté uniquement sur les fenêtres des séquences ``train`` ;
- rognage des features transformées puis conversion ``float32`` ;
- sélection du meilleur état sur la perte de validation, arrêt précoce ;
- le split ``test`` n'est évalué qu'après la sélection du modèle.
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ml.prefect.mlflow_utils.tracker import (
    ExperimentError,
    experiment_exit_code,
    log_sensor_experiment,
)
from ml.prefect.vision.params import PipelineParams

from .sensor_baseline import SPLIT_NAMES, binary_metrics, split_specimens
from .sensor_data import (
    AERun,
    SensorDataError,
    ae_cache_dir,
    atomic_write_json,
    load_ae_runs,
    sha256_file,
    utc_now,
)

SEQUENCE_ARCHITECTURES = ("cnn1d", "gru")
SEQUENCE_DEVICES = ("cpu", "auto", "cuda")
DROPOUT = 0.1


class SequenceError(ValueError):
    """Erreur de configuration, de données ou d'entraînement séquentiel."""


def _safe_name(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value.strip())
        and "/" not in value
        and "\\" not in value
        and value.strip() not in {".", ".."}
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
    )


@dataclass(frozen=True)
class SequenceConfig:
    """Hyperparamètres validés des modèles séquentiels."""

    architecture: str = "cnn1d"
    sequence_length: int = 8
    stride: int = 8
    hidden_size: int = 32
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    feature_clip: float = 10.0
    grad_clip: float = 1.0
    early_stopping_patience: int = 5
    seed: int = 42
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.architecture not in SEQUENCE_ARCHITECTURES:
            raise SequenceError(
                "architecture doit être cnn1d ou gru (reçu "
                f"{self.architecture!r})."
            )
        for key in (
            "sequence_length",
            "stride",
            "hidden_size",
            "epochs",
            "batch_size",
            "early_stopping_patience",
            "seed",
        ):
            value = getattr(self, key)
            if not _is_int(value):
                raise SequenceError(f"{key} doit être un entier.")
        if self.sequence_length < 2:
            raise SequenceError("sequence_length doit être >= 2.")
        if self.stride < 1:
            raise SequenceError("stride doit être >= 1.")
        if self.hidden_size < 1:
            raise SequenceError("hidden_size doit être >= 1.")
        if self.epochs < 1:
            raise SequenceError("epochs doit être >= 1.")
        if self.batch_size < 1:
            raise SequenceError("batch_size doit être >= 1.")
        if self.early_stopping_patience < 1:
            raise SequenceError("early_stopping_patience doit être >= 1.")
        for key in (
            "learning_rate",
            "weight_decay",
            "feature_clip",
            "grad_clip",
        ):
            value = getattr(self, key)
            if not _is_number(value) or not math.isfinite(float(value)):
                raise SequenceError(f"{key} doit être un nombre fini.")
        if float(self.learning_rate) <= 0:
            raise SequenceError("learning_rate doit être > 0.")
        if float(self.weight_decay) < 0:
            raise SequenceError("weight_decay doit être >= 0.")
        if float(self.feature_clip) <= 0:
            raise SequenceError("feature_clip doit être > 0.")
        if float(self.grad_clip) <= 0:
            raise SequenceError("grad_clip doit être > 0.")
        if self.device not in SEQUENCE_DEVICES:
            raise SequenceError("device doit être cpu, auto ou cuda.")
        for key in (
            "sequence_length",
            "stride",
            "hidden_size",
            "epochs",
            "batch_size",
            "early_stopping_patience",
            "seed",
        ):
            object.__setattr__(self, key, int(getattr(self, key)))
        for key in (
            "learning_rate",
            "weight_decay",
            "feature_clip",
            "grad_clip",
        ):
            object.__setattr__(self, key, float(getattr(self, key)))


@dataclass(frozen=True)
class SequenceDataset:
    """Séquences brutes extraites des runs AE."""

    X: np.ndarray
    y: np.ndarray
    specimen: np.ndarray
    condition: np.ndarray
    feature_names: tuple[str, ...]
    early_fraction: float
    late_fraction: float
    sequence_length: int
    stride: int
    runs_total: int
    runs_used: int
    runs_skipped: int
    sequences_early: int
    sequences_late: int


def _phase_fractions(early_fraction: float, late_fraction: float) -> tuple[float, float]:
    if not _is_number(early_fraction):
        raise SequenceError("early_fraction doit être un nombre.")
    if not _is_number(late_fraction):
        raise SequenceError("late_fraction doit être un nombre.")
    early = float(early_fraction)
    late = float(late_fraction)
    if not (0 < early <= 0.5):
        raise SequenceError("early_fraction doit être dans ]0, 0.5].")
    if not (0 < late <= 0.5):
        raise SequenceError("late_fraction doit être dans ]0, 0.5].")
    if early + late >= 1.0:
        raise SequenceError("early_fraction + late_fraction doit être < 1.")
    return early, late


def _sequence_slices(
    indices: np.ndarray, length: int, stride: int
) -> list[np.ndarray]:
    """Découpe des indices contigus en fenêtres de longueur fixe."""
    if indices.size < length:
        return []
    windows: list[np.ndarray] = []
    breaks = np.flatnonzero(np.diff(indices) != 1) + 1
    for segment in np.split(indices, breaks):
        if segment.size < length:
            continue
        count = 1 + (segment.size - length) // stride
        for position in range(count):
            start = position * stride
            windows.append(segment[start : start + length])
    return windows


def build_phase_sequences(
    runs: Sequence[AERun],
    *,
    early_fraction: float,
    late_fraction: float,
    sequence_length: int = 8,
    stride: int = 8,
) -> SequenceDataset:
    """Extrait les séquences début/fin de vie de chaque run AE."""
    early, late = _phase_fractions(early_fraction, late_fraction)
    if not _is_int(sequence_length) or int(sequence_length) < 2:
        raise SequenceError("sequence_length doit être un entier >= 2.")
    if not _is_int(stride) or int(stride) < 1:
        raise SequenceError("stride doit être un entier >= 1.")
    length = int(sequence_length)
    step = int(stride)
    if not runs:
        raise SequenceError("Aucun run AE fourni pour construire les séquences.")

    feature_names: tuple[str, ...] | None = None
    feature_count: int | None = None
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    specimen_parts: list[np.ndarray] = []
    condition_parts: list[np.ndarray] = []
    runs_used = 0
    for run in runs:
        if feature_names is None:
            feature_names = tuple(run.feature_names)
            feature_count = len(feature_names)
            if feature_count < 1:
                raise SequenceError("Le run AE ne contient aucune feature.")
        elif tuple(run.feature_names) != feature_names:
            raise SequenceError(
                f"Noms de features incohérents pour {run.condition}."
            )
        features = np.asarray(run.features, dtype=np.float64)
        if (
            features.ndim != 2
            or feature_count is None
            or features.shape[1] != feature_count
            or features.shape[0] == 0
            or not np.isfinite(features).all()
        ):
            raise SequenceError(
                f"Features invalides pour {run.condition}/sample_{run.specimen:02d}."
            )
        cycles = np.asarray(run.time_cycle, dtype=np.float64)
        if (
            cycles.ndim != 1
            or cycles.size != features.shape[0]
            or not np.isfinite(cycles).all()
            or np.any(np.diff(cycles) < 0)
        ):
            raise SequenceError(
                f"Cycles invalides pour {run.condition}/sample_{run.specimen:02d}."
            )
        cycles_max = float(cycles.max())
        if cycles_max <= 0:
            raise SequenceError(
                f"Cycle maximal invalide pour {run.condition}/sample_{run.specimen:02d}."
            )
        normalized = cycles / cycles_max
        early_mask = normalized <= early + 1e-12
        late_mask = normalized >= (1.0 - late) - 1e-12
        overlap = early_mask & late_mask
        if overlap.any():
            late_mask = late_mask & ~overlap

        run_parts: list[np.ndarray] = []
        run_labels: list[np.ndarray] = []
        for label, mask in ((0, early_mask), (1, late_mask)):
            indices = np.flatnonzero(mask)
            windows = _sequence_slices(indices, length, step)
            if not windows:
                continue
            starts = np.stack(windows, axis=0)
            run_parts.append(features[starts])
            run_labels.append(
                np.full(len(windows), label, dtype=np.int64)
            )
        if not run_parts:
            continue
        run_x = np.concatenate(run_parts, axis=0)
        run_y = np.concatenate(run_labels, axis=0)
        x_parts.append(run_x)
        y_parts.append(run_y)
        specimen_parts.append(
            np.full(run_y.size, int(run.specimen), dtype=np.int64)
        )
        condition_parts.append(
            np.full(run_y.size, run.condition, dtype=object)
        )
        runs_used += 1

    if not x_parts:
        raise SequenceError(
            "Aucune séquence extraite : réduire sequence_length ou vérifier les runs."
        )
    assert feature_names is not None
    x = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    specimens = np.concatenate(specimen_parts, axis=0)
    conditions = np.concatenate(condition_parts, axis=0).astype(str)
    if x.ndim != 3 or x.shape[1] != length or len(y) != x.shape[0]:
        raise SequenceError("Dataset séquentiel incohérent.")
    if len(np.unique(y)) < 2:
        raise SequenceError(
            "Le dataset séquentiel doit contenir les classes début et fin de vie."
        )
    sequences_early = int((y == 0).sum())
    sequences_late = int((y == 1).sum())
    return SequenceDataset(
        X=x,
        y=y,
        specimen=specimens,
        condition=conditions,
        feature_names=tuple(feature_names),
        early_fraction=early,
        late_fraction=late,
        sequence_length=length,
        stride=step,
        runs_total=len(runs),
        runs_used=runs_used,
        runs_skipped=len(runs) - runs_used,
        sequences_early=sequences_early,
        sequences_late=sequences_late,
    )


def fit_sequence_scaler(
    train_sequences: np.ndarray, feature_clip: float
) -> Any:
    """Ajuste un ``RobustScaler`` sur les fenêtres des séquences train."""
    if not _is_number(feature_clip) or float(feature_clip) <= 0:
        raise SequenceError("feature_clip doit être un nombre > 0.")
    x = np.asarray(train_sequences, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] < 1 or x.shape[2] < 1:
        raise SequenceError("Séquences train invalides pour le scaler.")
    if not np.isfinite(x).all():
        raise SequenceError("Séquences train non finies pour le scaler.")
    try:
        from sklearn.preprocessing import RobustScaler
    except ImportError as exc:  # pragma: no cover - dépend de l'environnement
        raise SequenceError(
            "scikit-learn est requis pour la normalisation des séquences."
        ) from exc
    scaler = RobustScaler()
    scaler.fit(x.reshape(-1, x.shape[2]))
    return scaler


def transform_sequences(
    sequences: np.ndarray, scaler: Any, feature_clip: float
) -> np.ndarray:
    """Applique le scaler puis rogne les features dans ``[-clip, clip]``."""
    if not _is_number(feature_clip) or float(feature_clip) <= 0:
        raise SequenceError("feature_clip doit être un nombre > 0.")
    x = np.asarray(sequences, dtype=np.float64)
    if x.ndim != 3:
        raise SequenceError("Séquences invalides pour la transformation.")
    if x.shape[0] == 0:
        raise SequenceError("Aucune séquence à transformer.")
    flat = x.reshape(-1, x.shape[2])
    transformed = scaler.transform(flat)
    transformed = transformed.reshape(x.shape)
    limit = float(feature_clip)
    transformed = np.clip(transformed, -limit, limit).astype(np.float32)
    if not np.isfinite(transformed).all():
        raise SequenceError("Valeurs non finies après normalisation.")
    return transformed


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - dépend de l'environnement
        raise SequenceError(
            "PyTorch est requis pour les modèles séquentiels capteurs."
        ) from exc
    return torch


def resolve_device(requested: str) -> Any:
    """Résout ``cpu``/``auto``/``cuda`` vers un ``torch.device``."""
    if requested not in SEQUENCE_DEVICES:
        raise SequenceError("device doit être cpu, auto ou cuda.")
    torch = _require_torch()
    if requested == "cpu":
        return torch.device("cpu")
    available = bool(torch.cuda.is_available())
    if requested == "auto":
        return torch.device("cuda" if available else "cpu")
    if not available:
        raise SequenceError("CUDA demandé mais aucun GPU CUDA n'est disponible.")
    return torch.device("cuda")


def build_sequence_model(
    architecture: str,
    n_features: int,
    hidden_size: int,
    seed: int,
) -> Any:
    """Construit le modèle CNN 1D ou GRU (logit unique en sortie)."""
    if architecture not in SEQUENCE_ARCHITECTURES:
        raise SequenceError("architecture doit être cnn1d ou gru.")
    if not _is_int(n_features) or int(n_features) < 1:
        raise SequenceError("n_features doit être un entier >= 1.")
    if not _is_int(hidden_size) or int(hidden_size) < 1:
        raise SequenceError("hidden_size doit être un entier >= 1.")
    torch = _require_torch()
    nn = torch.nn
    torch.manual_seed(int(seed))
    features = int(n_features)
    hidden = int(hidden_size)

    if architecture == "cnn1d":
        class Cnn1D(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv1 = nn.Conv1d(features, hidden, kernel_size=3, padding=1)
                self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
                self.activation = nn.ReLU()
                self.dropout = nn.Dropout(DROPOUT)
                self.head = nn.Linear(hidden * 2, 1)

            def forward(self, inputs: Any) -> Any:
                # (batch, séquence, features) -> (batch, features, séquence)
                hidden_state = self.activation(self.conv1(inputs.transpose(1, 2)))
                hidden_state = self.activation(self.conv2(hidden_state))
                mean = hidden_state.mean(dim=-1)
                maximum = hidden_state.max(dim=-1).values
                pooled = torch.cat((mean, maximum), dim=1)
                return self.head(self.dropout(pooled)).squeeze(-1)

        return Cnn1D()

    class GruClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gru = nn.GRU(
                input_size=features,
                hidden_size=hidden,
                batch_first=True,
            )
            self.dropout = nn.Dropout(DROPOUT)
            self.head = nn.Linear(hidden, 1)

        def forward(self, inputs: Any) -> Any:
            _, final = self.gru(inputs)
            return self.head(self.dropout(final[-1])).squeeze(-1)

    return GruClassifier()


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(logits, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _loss_value(
    torch: Any, logits: np.ndarray, labels: np.ndarray, device: Any
) -> float:
    criterion = torch.nn.BCEWithLogitsLoss()
    target = torch.from_numpy(
        np.ascontiguousarray(labels, dtype=np.float32)
    ).to(device)
    values = torch.from_numpy(
        np.ascontiguousarray(logits, dtype=np.float32)
    ).to(device)
    return float(criterion(values, target).item())


def _history_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray
) -> dict[str, Any]:
    metrics = binary_metrics(y_true, y_pred, y_score)
    return {
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "f1_late": metrics["f1_late"],
        "roc_auc": metrics["roc_auc"],
    }


def train_sequence_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    config: SequenceConfig,
    *,
    model_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Entraîne un modèle séquentiel avec sélection sur la validation."""
    torch = _require_torch()
    from torch.utils.data import DataLoader, TensorDataset

    X_train = np.asarray(X_train, dtype=np.float32)
    X_valid = np.asarray(X_valid, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_valid = np.asarray(y_valid, dtype=np.int64)
    if X_train.ndim != 3 or X_valid.ndim != 3:
        raise SequenceError("Séquences d'entraînement/validation invalides.")
    if X_train.shape[1:] != X_valid.shape[1:]:
        raise SequenceError("Dimensions de séquences incohérentes entre splits.")
    if len(y_train) != X_train.shape[0] or len(y_valid) != X_valid.shape[0]:
        raise SequenceError("Nombre de labels incohérent avec les séquences.")
    if not np.isfinite(X_train).all() or not np.isfinite(X_valid).all():
        raise SequenceError("Séquences non finies avant entraînement.")
    if len(np.unique(y_train)) < 2:
        raise SequenceError("Le train séquentiel doit contenir les deux classes.")

    device = resolve_device(config.device)
    seed = int(config.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    n_features = int(X_train.shape[2])
    if model_factory is None:
        model = build_sequence_model(
            config.architecture,
            n_features,
            int(config.hidden_size),
            seed,
        )
    else:
        model = model_factory(
            config.architecture,
            n_features,
            int(config.hidden_size),
            seed,
        )
    model = model.to(device)

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X_train)),
        torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32)),
    )
    loader = DataLoader(
        train_dataset,
        batch_size=min(int(config.batch_size), len(train_dataset)),
        shuffle=True,
        generator=generator,
    )
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    history: list[dict[str, Any]] = []
    best_state: dict[str, Any] | None = None
    best_valid_loss = math.inf
    best_epoch = 0
    stale_epochs = 0
    early_stopped = False
    started = time.perf_counter()

    for epoch in range(1, int(config.epochs) + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(config.grad_clip)
                )
            optimizer.step()
            count = int(batch_y.shape[0])
            total_loss += float(loss.item()) * count
            total_examples += count
        train_loss = total_loss / max(total_examples, 1)

        valid_logits = _predict_probabilities_logits(
            torch, model, X_valid, device
        )
        valid_loss = _loss_value(torch, valid_logits, y_valid, device)
        valid_probabilities = _sigmoid(valid_logits)
        valid_predictions = (valid_probabilities >= 0.5).astype(np.int64)
        valid_summary = _history_metrics(
            y_valid, valid_predictions, valid_probabilities
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "valid_loss": float(valid_loss),
                **valid_summary,
            }
        )
        if valid_loss < best_valid_loss - 1e-6:
            best_valid_loss = valid_loss
            best_epoch = epoch
            stale_epochs = 0
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale_epochs += 1
            if stale_epochs >= int(config.early_stopping_patience):
                early_stopped = True
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    duration = time.perf_counter() - started
    n_parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    return {
        "model": model,
        "device": str(device),
        "history": history,
        "best_epoch": int(best_epoch),
        "epochs_ran": len(history),
        "early_stopped": bool(early_stopped),
        "best_valid_loss": float(best_valid_loss),
        "n_parameters": n_parameters,
        "train_duration_seconds": float(duration),
    }


def _predict_probabilities_logits(
    torch: Any,
    model: Any,
    sequences: np.ndarray,
    device: Any,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, sequences.shape[0], batch_size):
            batch = torch.from_numpy(
                np.ascontiguousarray(sequences[start : start + batch_size])
            ).to(device)
            outputs.append(logits_to_numpy(model(batch)))
    if not outputs:
        return np.zeros((0,), dtype=np.float64)
    return np.concatenate(outputs, axis=0)


def logits_to_numpy(logits: Any) -> np.ndarray:
    return logits.detach().cpu().numpy().astype(np.float64)


def _evaluate_split(
    torch: Any,
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    device: Any,
    majority_class: int,
) -> dict[str, Any]:
    logits = _predict_probabilities_logits(torch, model, X, device)
    probabilities = _sigmoid(logits)
    predictions = (probabilities >= 0.5).astype(np.int64)
    metrics = binary_metrics(y, predictions, probabilities)
    metrics["majority_baseline_accuracy"] = float(
        (y == majority_class).mean()
    )
    return metrics


def compute_phase_sequence(
    dataset: SequenceDataset,
    specimen_split: Mapping[str, Sequence[int]],
    config: SequenceConfig,
    *,
    model_factory: Callable[..., Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ajuste le scaler sur train, entraîne puis évalue le modèle séquentiel."""
    if not isinstance(config, SequenceConfig):
        raise SequenceError("config doit être une SequenceConfig.")
    names = tuple(specimen_split.keys())
    if set(names) != set(SPLIT_NAMES):
        raise SequenceError("specimen_split doit contenir train, valid et test.")
    split_sets = {
        name: {int(value) for value in specimen_split[name]} for name in names
    }
    if len({frozenset(values) for values in split_sets.values()}) != len(names):
        raise SequenceError("Un spécimen apparaît dans plusieurs splits.")
    union = set().union(*split_sets.values())
    dataset_specimens = {int(value) for value in np.unique(dataset.specimen)}
    if union != dataset_specimens:
        raise SequenceError(
            "Le split par spécimen ne couvre pas exactement les spécimens du dataset."
        )
    for name in names:
        if not split_sets[name]:
            raise SequenceError(f"Split vide : {name}.")

    masks = {
        name: np.isin(dataset.specimen, list(split_sets[name])) for name in names
    }
    y = {name: dataset.y[masks[name]] for name in names}
    if len(y["train"]) == 0 or len(y["valid"]) == 0 or len(y["test"]) == 0:
        raise SequenceError("Chaque split doit contenir au moins une séquence.")
    if len(np.unique(y["train"])) < 2:
        raise SequenceError("Le train séquentiel doit contenir les deux classes.")

    scaler = fit_sequence_scaler(
        dataset.X[masks["train"]], float(config.feature_clip)
    )
    X = {
        name: transform_sequences(
            dataset.X[masks[name]], scaler, float(config.feature_clip)
        )
        for name in names
    }
    fit_windows = int(masks["train"].sum()) * int(dataset.sequence_length)

    try:
        training = train_sequence_classifier(
            X["train"],
            y["train"],
            X["valid"],
            y["valid"],
            config,
            model_factory=model_factory,
        )
    except SequenceError:
        raise
    except RuntimeError as exc:
        raise SequenceError(f"Échec de l'entraînement PyTorch : {exc}") from exc

    torch = _require_torch()
    model = training["model"]
    device = torch.device(training["device"])
    majority_class = 1 if float(y["train"].mean()) > 0.5 else 0
    metrics = {
        name: _evaluate_split(
            torch, model, X[name], y[name], device, majority_class
        )
        for name in names
    }

    per_condition_test: dict[str, Any] = {}
    test_conditions = dataset.condition[masks["test"]]
    for condition in sorted(set(test_conditions.tolist())):
        condition_mask = test_conditions == condition
        condition_metrics = _evaluate_split(
            torch,
            model,
            X["test"][condition_mask],
            y["test"][condition_mask],
            device,
            majority_class,
        )
        per_condition_test[str(condition)] = condition_metrics

    by_condition: dict[str, Any] = {}
    for condition in sorted(set(dataset.condition.tolist())):
        condition_mask = dataset.condition == condition
        by_condition[str(condition)] = {
            "sequences": int(condition_mask.sum()),
            "sequences_early": int(
                ((dataset.y == 0) & condition_mask).sum()
            ),
            "sequences_late": int(((dataset.y == 1) & condition_mask).sum()),
        }
    by_split = {
        name: {
            "sequences": int(masks[name].sum()),
            "sequences_early": int((y[name] == 0).sum()),
            "sequences_late": int((y[name] == 1).sum()),
        }
        for name in names
    }
    feature_names_sha = hashlib.sha256(
        "\n".join(dataset.feature_names).encode("utf-8")
    ).hexdigest()
    body = {
        "task": "phase_sequence_classification",
        "positive_class": "late_life",
        "negative_class": "early_life",
        "label_definition": {
            "normalization": "cycle / dernier cycle enregistre du run",
            "early_life": f"cycle_normalise <= {dataset.early_fraction}",
            "late_life": (
                f"cycle_normalise >= {1.0 - dataset.late_fraction:.12g}"
            ),
            "middle_excluded": True,
            "sequence_rule": (
                "fenetres consecutives d'une meme phase, longueur fixe et "
                "pas fixe sans melanger debut et fin de vie"
            ),
            "note": (
                "Proxy temporel derive des cycles enregistres ; aucun label "
                "externe de defaillance n'est disponible dans les fichiers."
            ),
        },
        "dataset": {
            "runs_total": dataset.runs_total,
            "runs_used": dataset.runs_used,
            "runs_skipped": dataset.runs_skipped,
            "sequence_length": dataset.sequence_length,
            "stride": dataset.stride,
            "sequences_selected": int(len(dataset.y)),
            "sequences_early": dataset.sequences_early,
            "sequences_late": dataset.sequences_late,
            "windows_in_sequences": int(
                len(dataset.y) * dataset.sequence_length
            ),
            "features": int(dataset.X.shape[2]),
            "feature_names_sha256": feature_names_sha,
            "specimens": sorted(int(value) for value in np.unique(dataset.specimen)),
            "conditions": sorted(
                set(str(value) for value in np.unique(dataset.condition).tolist())
            ),
            "by_condition": by_condition,
            "by_split": by_split,
        },
        "split": {
            "by": "specimen",
            "specimens": {name: sorted(split_sets[name]) for name in names},
        },
        "preprocessing": {
            "scaler": "RobustScaler",
            "fit_split": "train",
            "fit_scope": "fenetres des sequences train uniquement",
            "fit_sequences": int(masks["train"].sum()),
            "fit_windows": fit_windows,
            "feature_clip": float(config.feature_clip),
            "output_dtype": "float32",
        },
        "model": {
            "architecture": config.architecture,
            "hidden_size": int(config.hidden_size),
            "dropout": DROPOUT,
            "n_parameters": int(training["n_parameters"]),
            "optimizer": "AdamW",
            "loss": "BCEWithLogitsLoss",
            "batch_size": int(config.batch_size),
            "learning_rate": float(config.learning_rate),
            "weight_decay": float(config.weight_decay),
            "grad_clip": float(config.grad_clip),
            "early_stopping_patience": int(config.early_stopping_patience),
            "selection_metric": "valid_loss",
            "best_epoch": int(training["best_epoch"]),
            "epochs_ran": int(training["epochs_ran"]),
            "early_stopped": bool(training["early_stopped"]),
            "best_valid_loss": float(training["best_valid_loss"]),
            "device": training["device"],
            "train_duration_seconds": float(training["train_duration_seconds"]),
        },
        "history": training["history"],
        "metrics": metrics,
        "per_condition_test": per_condition_test,
    }
    artifacts = {
        "scaler_center": [float(value) for value in scaler.center_.tolist()],
        "scaler_scale": [float(value) for value in scaler.scale_.tolist()],
        "fit_sequences": int(masks["train"].sum()),
        "fit_windows": fit_windows,
        "best_epoch": int(training["best_epoch"]),
        "history": training["history"],
    }
    return body, artifacts


def config_from_params(
    params: PipelineParams,
    *,
    architecture: str | None = None,
    device: str | None = None,
) -> SequenceConfig:
    values = params.value("sensors.sequence")
    if not isinstance(values, Mapping):
        raise SequenceError("Section sensors.sequence absente ou invalide.")
    payload = dict(values)
    payload.pop("name", None)
    if architecture is not None:
        payload["architecture"] = architecture
    if device is not None:
        payload["device"] = device
    try:
        config = SequenceConfig(**payload)
    except TypeError as exc:
        raise SequenceError(
            f"Configuration sensors.sequence invalide : {exc}"
        ) from exc
    return config


def _split_ratios(params: PipelineParams) -> dict[str, float]:
    raw = params.value("sensors.split.ratios")
    return {key: float(raw[key]) for key in SPLIT_NAMES}


def _default_name(params: PipelineParams) -> str:
    raw = params.value("sensors.sequence.name")
    if not _safe_name(raw):
        raise SequenceError("sensors.sequence.name invalide.")
    return str(raw).strip()


def _resolve_name(params: PipelineParams, name: str | None) -> str:
    chosen = _default_name(params) if name is None else str(name).strip()
    if not _safe_name(chosen):
        raise SequenceError(
            "Nom de séquence invalide (pas de séparateur de chemin ni '..')."
        )
    return chosen


def _output_path(
    params: PipelineParams, name: str, output_path: str | Path | None
) -> Path:
    if output_path is not None:
        return Path(output_path).expanduser().resolve()
    reports_dir = params.path("sensors.reports_dir")
    if reports_dir is None:
        raise SequenceError("sensors.reports_dir est obligatoire.")
    return reports_dir / "sequence" / f"{name}.json"


def plan_sensor_sequence(
    params: PipelineParams,
    *,
    name: str | None = None,
    architecture: str | None = None,
    output_path: str | Path | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    chosen = _resolve_name(params, name)
    target = _output_path(params, chosen, output_path)
    processed_dir = params.path("sensors.processed_dir")
    if processed_dir is None:
        raise SequenceError("sensors.processed_dir est obligatoire.")
    tracking_dir = params.path("sensors.tracking_dir")
    if tracking_dir is None:
        raise SequenceError("sensors.tracking_dir est obligatoire.")
    config = config_from_params(
        params, architecture=architecture, device=device
    )
    early = float(params.value("sensors.baseline.early_fraction"))
    late = float(params.value("sensors.baseline.late_fraction"))
    split_seed_raw = params.value("sensors.split.seed")
    if not _is_int(split_seed_raw):
        raise SequenceError("sensors.split.seed doit être un entier.")
    split_seed = int(split_seed_raw)
    ratios = _split_ratios(params)
    cache_manifest = ae_cache_dir(processed_dir) / "manifest.json"
    return {
        "name": chosen,
        "architecture": config.architecture,
        "processed_dir": processed_dir,
        "cache_manifest": cache_manifest,
        "cache_ready": cache_manifest.is_file(),
        "output_path": target,
        "output_exists": target.exists(),
        "tracking_dir": tracking_dir,
        "mlflow_experiment": str(params.value("sensors.mlflow_experiment")),
        "mlflow_tracking_uri": params.value("sensors.mlflow_tracking_uri"),
        "ratios": ratios,
        "split_seed": split_seed,
        "early_fraction": early,
        "late_fraction": late,
        "config": asdict(config),
        "params_sha256": params.sha256,
    }


def _format_plan_lines(plan: dict[str, Any]) -> list[str]:
    config = plan["config"]
    lines = [
        "Séquence temporelle AE — classification debut/fin de vie",
        f"  Nom              : {plan['name']}",
        f"  Architecture     : {plan['architecture']}",
        f"  Cache AE         : {plan['processed_dir']} "
        f"({'present' if plan['cache_ready'] else 'absent'})",
        f"  Rapport JSON     : {plan['output_path']}"
        + (" (existant)" if plan["output_exists"] else ""),
        f"  Tracking JSON    : {plan['tracking_dir']}",
        f"  MLflow           : {plan['mlflow_experiment']} "
        f"(URI={plan['mlflow_tracking_uri'] or 'non configuree'})",
        f"  Cible            : early <= {plan['early_fraction']} | "
        f"late >= {1.0 - plan['late_fraction']:.6g} (cycles normalises)",
        f"  Split            : par specimen, ratios train/valid/test = "
        f"{plan['ratios']['train']}/{plan['ratios']['valid']}/"
        f"{plan['ratios']['test']}, seed={plan['split_seed']}",
        f"  Sequence         : longueur={config['sequence_length']} | "
        f"stride={config['stride']}",
        f"  Preprocessing    : RobustScaler (fit train) | "
        f"feature_clip={config['feature_clip']}",
        f"  Modele           : hidden={config['hidden_size']} | "
        f"epochs={config['epochs']} | batch={config['batch_size']} | "
        f"lr={config['learning_rate']} | weight_decay={config['weight_decay']}",
        f"  Regularisation   : grad_clip={config['grad_clip']} | "
        f"patience={config['early_stopping_patience']} | "
        f"sequence_seed={config['seed']}",
        f"  Device           : {config['device']}",
    ]
    return lines


def format_sequence_plan(plan: dict[str, Any]) -> str:
    lines = ["=" * 68, "PLAN SEQUENCE TEMPORELLE AE", "=" * 68]
    lines.extend(_format_plan_lines(plan))
    return "\n".join(lines)


def format_sequence_result(result: dict[str, Any]) -> str:
    status = result.get("status")
    if status == "plan":
        lines = [
            "=" * 68,
            "PLAN SEQUENCE TEMPORELLE AE",
            "=" * 68,
        ]
        lines.extend(_format_plan_lines(result["plan"]))
        lines.append(
            "\nAucune execution : relancez avec --execute pour entrainer et "
            "evaluer le modele sequentiel."
        )
        return "\n".join(lines)
    report = result["report"]
    plan = result["plan"]
    lines = [
        "=" * 68,
        "SEQUENCE TEMPORELLE AE — RESULTAT",
        "=" * 68,
    ]
    lines.extend(_format_plan_lines(plan))
    lines.append(f"  Rapport ecrit    : {result['report_path']}")
    dataset = report["dataset"]
    lines.append(
        f"  Dataset          : {dataset['runs_used']}/{dataset['runs_total']} runs | "
        f"{dataset['sequences_selected']} sequences "
        f"({dataset['sequences_early']} debut, {dataset['sequences_late']} fin) | "
        f"{dataset['windows_in_sequences']} fenetres | "
        f"{dataset['features']} features"
    )
    model = report["model"]
    lines.append(
        f"  Modele ajuste    : {model['architecture']} | "
        f"parametres={model['n_parameters']} | "
        f"meilleure_epoque={model['best_epoch']} | "
        f"epoques={model['epochs_ran']} | "
        f"arret_precoce={model['early_stopped']} | "
        f"fit={model['train_duration_seconds']:.2f}s | "
        f"device={model['device']}"
    )
    lines.append(
        "  Specimens        : "
        + " | ".join(
            f"{split}={report['split']['specimens'][split]}"
            for split in SPLIT_NAMES
        )
    )
    for split in SPLIT_NAMES:
        metrics = report["metrics"][split]
        auc = metrics["roc_auc"]
        balanced = metrics["balanced_accuracy"]
        lines.append(
            f"  {split:<6} : n={metrics['n_samples']} | "
            f"acc={metrics['accuracy']:.4f} | "
            f"bal_acc={balanced if balanced is None else f'{balanced:.4f}'} | "
            f"F1_late={metrics['f1_late']:.4f} | "
            f"AUC={auc if auc is None else f'{auc:.4f}'} | "
            f"baseline_majoritaire={metrics['majority_baseline_accuracy']:.4f}"
        )
    lines.append("  Test par condition :")
    for condition, metrics in report.get("per_condition_test", {}).items():
        lines.append(
            f"    {condition:<14} n={metrics['n_samples']:>5} "
            f"acc={metrics['accuracy']:.4f} f1_late={metrics['f1_late']:.4f}"
        )
    tracking = result.get("tracking")
    if isinstance(tracking, dict):
        lines.append(f"  Tracking JSON    : {tracking.get('record_file')}")
        mlflow = tracking.get("mlflow") or {}
        detail = f"  MLflow           : {mlflow.get('status')}"
        if mlflow.get("run_id"):
            detail += f" (run_id={mlflow['run_id']})"
        if mlflow.get("error"):
            detail += f" — {mlflow['error']}"
        lines.append(detail)
    return "\n".join(lines)


def run_sensor_sequence(
    params: PipelineParams,
    *,
    execute: bool = False,
    name: str | None = None,
    architecture: str | None = None,
    output_path: str | Path | None = None,
    device: str | None = None,
    overwrite: bool = False,
    tracking_dir: str | Path | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment: str | None = None,
    disable_mlflow: bool = False,
) -> dict[str, Any]:
    plan = plan_sensor_sequence(
        params,
        name=name,
        architecture=architecture,
        output_path=output_path,
        device=device,
    )
    if not execute:
        return {"status": "plan", "plan": plan}
    if not plan["cache_ready"]:
        raise SequenceError(
            "Cache AE absent : exécutez d'abord `python main.py sensors prepare`."
        )
    if plan["output_exists"] and not overwrite:
        raise SequenceError(
            f"Rapport déjà existant : {plan['output_path']} "
            "(utilisez --overwrite pour le remplacer)."
        )
    processed_dir = plan["processed_dir"]
    try:
        runs = load_ae_runs(processed_dir)
    except SensorDataError as exc:
        raise SequenceError(str(exc)) from exc
    config = SequenceConfig(**plan["config"])
    try:
        dataset = build_phase_sequences(
            runs,
            early_fraction=plan["early_fraction"],
            late_fraction=plan["late_fraction"],
            sequence_length=config.sequence_length,
            stride=config.stride,
        )
    except SequenceError:
        raise
    except ValueError as exc:
        raise SequenceError(str(exc)) from exc
    specimens = sorted(int(value) for value in np.unique(dataset.specimen))
    specimen_split = split_specimens(
        specimens, plan["ratios"], plan["split_seed"]
    )
    body, _ = compute_phase_sequence(dataset, specimen_split, config)
    manifest_path = ae_cache_dir(processed_dir) / "manifest.json"
    report = {
        "schema_version": 1,
        "name": plan["name"],
        "generated_at": utc_now(),
        "params_sha256": params.sha256,
        "provenance": {
            "ae_cache_manifest": "ae_features/manifest.json",
            "ae_cache_manifest_sha256": sha256_file(manifest_path),
        },
        "config": {
            "early_fraction": plan["early_fraction"],
            "late_fraction": plan["late_fraction"],
            "ratios": plan["ratios"],
            "split_seed": plan["split_seed"],
            **plan["config"],
        },
        **body,
    }
    report_path = atomic_write_json(plan["output_path"], report)
    try:
        tracking = log_sensor_experiment(
            report_path,
            params_path=params.source_path,
            tracking_dir=tracking_dir,
            mlflow_tracking_uri=mlflow_tracking_uri,
            mlflow_experiment=mlflow_experiment,
            disable_mlflow=disable_mlflow,
        )
    except ExperimentError as exc:
        raise SequenceError(
            f"Rapport écrit mais suivi d'expérience impossible : {exc}"
        ) from exc
    return {
        "status": "executed",
        "plan": plan,
        "report": report,
        "report_path": report_path,
        "tracking": tracking,
        "exit_code": experiment_exit_code(tracking),
    }
