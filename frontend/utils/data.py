"""Couche d'accès aux artefacts AeroSense pour le frontend Streamlit.

Le frontend lit uniquement des fichiers en lecture seule :

- ``data/`` (dataset préparé, manifeste, métadonnées et audits) ;
- ``runs/vision/`` (entraînements, expériences, évaluations, prédictions) ;
- ``params.yaml`` (configuration centralisée).

Toutes les fonctions coûteuses sont mises en cache avec ``st.cache_data``.
Les chemins sont résolus depuis la racine du dépôt (ou depuis ``AEROSENSE_ROOT``
dans Docker) : aucun chemin absolu propre à une machine n'est codé en dur.
"""

from __future__ import annotations

import json
import os
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import requests
import streamlit as st
import yaml

APP_DIR = Path(__file__).resolve().parents[1]

SPLIT_ORDER = ("train", "valid", "test")
CURVE_METRICS = (
    ("metrics/mAP50(B)", "mAP50"),
    ("metrics/mAP50-95(B)", "mAP50-95"),
    ("metrics/precision(B)", "Précision"),
    ("metrics/recall(B)", "Rappel"),
)
LOSS_CURVES = (
    ("train/box_loss", "Boîte", "Entraînement"),
    ("val/box_loss", "Boîte", "Validation"),
    ("train/cls_loss", "Classe", "Entraînement"),
    ("val/cls_loss", "Classe", "Validation"),
    ("train/dfl_loss", "DFL", "Entraînement"),
    ("val/dfl_loss", "DFL", "Validation"),
)
CLASS_COLORS = {
    "crack": "#EA580C",
    "dent": "#0891B2",
    "default": "#7C3AED",
}
SERIES_COLORS = (
    "#0B6BCB",
    "#0891B2",
    "#EA580C",
    "#7C3AED",
    "#16A34A",
    "#DC2626",
    "#64748B",
)


def _detect_root() -> Path:
    configured = os.environ.get("AEROSENSE_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    for candidate in (APP_DIR, APP_DIR.parent):
        if (candidate / "params.yaml").is_file():
            return candidate
    return APP_DIR


ROOT_DIR = _detect_root()


def _base_root(root: str | Path | None = None) -> Path:
    return Path(root).expanduser().resolve() if root else ROOT_DIR


def workspace_paths(
    root: str | Path | None = None,
) -> tuple[Path, Path, Path]:
    """Retourne ``(racine, dossier data, dossier runs/vision)``."""
    base = _base_root(root)
    return base, base / "data", base / "runs" / "vision"


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return dict(content) if isinstance(content, Mapping) else {}


def basename_any(path: Any) -> str:
    """Extrait le nom de fichier d'un chemin POSIX ou Windows."""
    if not path:
        return ""
    return str(path).replace("\\", "/").rstrip("/").split("/")[-1]


def _dataset_dir(base: Path, data_dir: Path) -> Path:
    explicit = (
        data_dir
        / "processed"
        / "vision"
        / "aircraft_damage_detection_v2"
    )
    if explicit.is_dir():
        return explicit
    vision_dir = data_dir / "processed" / "vision"
    if vision_dir.is_dir():
        candidates = sorted(
            (
                path
                for path in vision_dir.iterdir()
                if path.is_dir() and (path / "data.yaml").is_file()
            ),
            key=lambda item: item.name,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    params = _load_yaml(base / "params.yaml")
    paths = params.get("paths")
    if isinstance(paths, Mapping):
        dataset = paths.get("dataset")
        if isinstance(dataset, str) and dataset.strip():
            candidate = Path(dataset).expanduser()
            if not candidate.is_absolute():
                candidate = base / candidate
            if candidate.is_dir():
                return candidate.resolve()
    return explicit


def _class_names(data_yaml: Path) -> list[str]:
    content = _load_yaml(data_yaml)
    names = content.get("names")
    if isinstance(names, Mapping):
        def _sort_key(key: Any) -> tuple[int, str]:
            try:
                return (0, f"{int(key):06d}")
            except (TypeError, ValueError):
                return (1, str(key))

        return [str(names[key]) for key in sorted(names, key=_sort_key)]
    if isinstance(names, list):
        return [str(item) for item in names]
    return []


@st.cache_data(ttl=120, max_entries=8, show_spinner=False)
def dataset_summary(root: str | None = None) -> dict[str, Any]:
    """Calcule les statistiques agrégées du dataset préparé."""
    base, data_dir, _ = workspace_paths(root)
    dataset_dir = _dataset_dir(base, data_dir)
    data_yaml = dataset_dir / "data.yaml"
    classes = _class_names(data_yaml) if data_yaml.is_file() else []
    manifest_path = data_dir / "metadata" / "vision" / "split_manifest.csv"

    if manifest_path.is_file():
        try:
            frame = pd.read_csv(manifest_path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
            frame = pd.DataFrame()
    else:
        frame = pd.DataFrame()

    total_images = 0
    total_groups = 0
    total_boxes = 0
    empty_labels = 0
    class_counts: dict[str, int] = {name: 0 for name in classes}
    splits: dict[str, dict[str, Any]] = {}

    if not frame.empty:
        split_col = "new_split" if "new_split" in frame.columns else None
        count_cols = [
            col for col in frame.columns if str(col).endswith("_count")
        ]
        for name in classes:
            column = f"{name}_count"
            if column in frame.columns:
                class_counts[name] = int(
                    pd.to_numeric(frame[column], errors="coerce")
                    .fillna(0)
                    .sum()
                )
        numeric_counts = frame[count_cols].apply(
            pd.to_numeric, errors="coerce"
        ).fillna(0)
        total_boxes = int(numeric_counts.to_numpy().sum()) if count_cols else 0
        empty_labels = (
            int((numeric_counts.sum(axis=1) == 0).sum())
            if count_cols
            else 0
        )
        total_images = int(len(frame))
        if "group_id" in frame.columns:
            total_groups = int(frame["group_id"].nunique(dropna=True))
        else:
            total_groups = total_images

        if split_col:
            present = [
                split for split in SPLIT_ORDER if split in set(frame[split_col])
            ]
            extras = sorted(
                {
                    str(value)
                    for value in frame[split_col].dropna().unique()
                    if str(value) not in present
                }
            )
            for split in present + extras:
                subset = frame[frame[split_col] == split]
                images = int(len(subset))
                ratio = images / total_images if total_images else 0.0
                groups = (
                    int(subset["group_id"].nunique(dropna=True))
                    if "group_id" in subset.columns
                    else images
                )
                subset_counts = subset[count_cols].apply(
                    pd.to_numeric, errors="coerce"
                ).fillna(0)
                split_boxes = (
                    int(subset_counts.to_numpy().sum()) if count_cols else 0
                )
                splits[split] = {
                    "images": images,
                    "groups": groups,
                    "ratio": ratio,
                    "boxes": split_boxes,
                    "empty": (
                        int((subset_counts.sum(axis=1) == 0).sum())
                        if count_cols
                        else 0
                    ),
                    "classes": {
                        name: int(
                            pd.to_numeric(
                                subset.get(f"{name}_count", pd.Series(dtype=float)),
                                errors="coerce",
                            )
                            .fillna(0)
                            .sum()
                        )
                        for name in classes
                    },
                }
    else:
        for split in SPLIT_ORDER:
            image_dir = dataset_dir / split / "images"
            if image_dir.is_dir():
                images = sum(1 for item in image_dir.iterdir() if item.is_file())
                if images:
                    splits[split] = {
                        "images": images,
                        "groups": images,
                        "ratio": 0.0,
                        "boxes": 0,
                        "empty": 0,
                        "classes": {name: 0 for name in classes},
                    }
                    total_images += images
        total_groups = total_images
        if total_images:
            for stats in splits.values():
                stats["ratio"] = stats["images"] / total_images

    return {
        "dataset_dir": str(dataset_dir),
        "dataset_name": dataset_dir.name,
        "version": (
            dataset_dir.name.rsplit("_", 1)[-1]
            if "_" in dataset_dir.name
            else dataset_dir.name
        ),
        "classes": classes,
        "class_counts": class_counts,
        "splits": splits,
        "split_order": list(splits.keys()),
        "total_images": total_images,
        "total_groups": total_groups,
        "total_boxes": total_boxes,
        "empty_labels": empty_labels,
        "manifest_available": manifest_path.is_file(),
        "manifest_path": str(manifest_path),
    }


@st.cache_data(ttl=120, max_entries=4, show_spinner=False)
def load_manifest(root: str | None = None) -> pd.DataFrame:
    """Charge le manifeste de split s'il existe."""
    _, data_dir, _ = workspace_paths(root)
    manifest_path = data_dir / "metadata" / "vision" / "split_manifest.csv"
    if not manifest_path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(manifest_path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _resolve_dataset_file(
    dataset_dir: Path,
    relative_path: str,
    split_hint: str,
    kind: str,
) -> Path | None:
    if not relative_path:
        return None
    candidate = dataset_dir / relative_path.replace("\\", "/")
    if candidate.is_file():
        return candidate
    filename = basename_any(relative_path)
    if split_hint and filename:
        fallback = dataset_dir / split_hint / kind / filename
        if fallback.is_file():
            return fallback
    return None


@st.cache_data(ttl=120, max_entries=64, show_spinner=False)
def sample_annotated_images(
    split: str,
    class_filter: str,
    count: int,
    seed: int,
    root: str | None = None,
) -> list[dict[str, Any]]:
    """Échantillonne des images du manifeste pour la galerie annotée."""
    base, data_dir, _ = workspace_paths(root)
    manifest_path = data_dir / "metadata" / "vision" / "split_manifest.csv"
    if not manifest_path.is_file():
        return []
    try:
        frame = pd.read_csv(manifest_path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return []
    if frame.empty:
        return []

    if split != "all" and "new_split" in frame.columns:
        frame = frame[frame["new_split"] == split]
    count_cols = [
        col for col in frame.columns if str(col).endswith("_count")
    ]
    if class_filter == "empty":
        if not count_cols:
            return []
        counts = frame[count_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        frame = frame[counts.sum(axis=1) == 0]
    elif class_filter != "all":
        column = f"{class_filter}_count"
        if column not in frame.columns:
            return []
        values = pd.to_numeric(frame[column], errors="coerce").fillna(0)
        frame = frame[values > 0]

    if frame.empty or "image_path" not in frame.columns:
        return []
    sample_size = max(1, min(int(count), len(frame)))
    sampled = frame.sample(n=sample_size, random_state=int(seed))
    sampled = sampled.sort_values("image")
    dataset_dir = _dataset_dir(base, data_dir)
    records: list[dict[str, Any]] = []
    for _, row in sampled.iterrows():
        source_split = str(row.get("source_split", split))
        image_path = _resolve_dataset_file(
            dataset_dir,
            str(row.get("image_path", "")),
            source_split,
            "images",
        )
        if image_path is None:
            continue
        label_path = _resolve_dataset_file(
            dataset_dir,
            str(row.get("label_path", "")),
            source_split,
            "labels",
        )
        class_counts = {
            str(col)[: -len("_count")]: int(
                pd.to_numeric(row.get(col, 0), errors="coerce") or 0
            )
            for col in count_cols
        }
        records.append(
            {
                "image_name": str(row.get("image", image_path.name)),
                "image_path": str(image_path),
                "label_path": str(label_path) if label_path else "",
                "split": str(row.get("new_split", split)),
                "source_split": source_split,
                "group_id": str(row.get("group_id", "")),
                "boxes": int(sum(class_counts.values())),
                "class_counts": class_counts,
            }
        )
    return records


def _load_font(size: int = 15) -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - anciennes versions Pillow
        return ImageFont.load_default()


@st.cache_data(ttl=300, max_entries=96, show_spinner=False)
def annotated_image_bytes(
    image_path: str,
    label_path: str,
    class_names: tuple[str, ...] = ("crack", "dent"),
    max_size: int = 900,
) -> bytes | None:
    """Retourne une image redimensionnée avec ses boîtes YOLO dessinées."""
    try:
        from PIL import Image, ImageDraw, ImageOps
    except ImportError:  # pragma: no cover - dépend de l'environnement
        return None
    try:
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except OSError:
        return None

    boxes: list[tuple[int, float, float, float, float]] = []
    if label_path and Path(label_path).is_file():
        try:
            lines = Path(label_path).read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(float(parts[0]))
                xc, yc, width, height = (float(value) for value in parts[1:5])
            except ValueError:
                continue
            boxes.append((cls_id, xc, yc, width, height))

    image.thumbnail((max_size, max_size))
    draw = ImageDraw.Draw(image)
    width_px, height_px = image.size
    stroke = max(2, int(min(width_px, height_px) / 260))
    font = _load_font(max(12, int(min(width_px, height_px) / 38)))
    for cls_id, xc, yc, box_w, box_h in boxes:
        class_name = (
            class_names[cls_id]
            if 0 <= cls_id < len(class_names)
            else str(cls_id)
        )
        color = CLASS_COLORS.get(class_name.lower(), CLASS_COLORS["default"])
        x0 = max(0, int((xc - box_w / 2) * width_px))
        y0 = max(0, int((yc - box_h / 2) * height_px))
        x1 = min(width_px - 1, int((xc + box_w / 2) * width_px))
        y1 = min(height_px - 1, int((yc + box_h / 2) * height_px))
        if x1 <= x0 or y1 <= y0:
            continue
        draw.rectangle([x0, y0, x1, y1], outline=color, width=stroke)
        text = class_name
        text_box = draw.textbbox((0, 0), text, font=font)
        text_w = text_box[2] - text_box[0]
        text_h = text_box[3] - text_box[1]
        label_y = y0 - text_h - 6 if y0 - text_h - 6 >= 0 else y0 + 2
        draw.rectangle(
            [x0, label_y, x0 + text_w + 10, label_y + text_h + 6],
            fill=color,
        )
        draw.text(
            (x0 + 5, label_y + 2),
            text,
            fill="white",
            font=font,
        )

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def render_detections(
    image_bytes: bytes,
    detections: Sequence[Mapping[str, Any]],
    *,
    max_size: int = 1100,
) -> bytes | None:
    """Dessine les boîtes de détection sur une image et retourne un PNG."""
    try:
        from PIL import Image, ImageDraw, ImageOps
    except ImportError:  # pragma: no cover - dépend de l'environnement
        return None
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError):
        return None
    original_width, original_height = image.size
    if original_width < 1 or original_height < 1:
        return None
    image.thumbnail((max_size, max_size))
    draw = ImageDraw.Draw(image)
    width_px, height_px = image.size
    scale_x = width_px / original_width
    scale_y = height_px / original_height
    stroke = max(2, int(min(width_px, height_px) / 260))
    font = _load_font(max(12, int(min(width_px, height_px) / 38)))
    for detection in detections:
        if not isinstance(detection, Mapping):
            continue
        bbox = detection.get("bbox_xyxy")
        if not isinstance(bbox, Sequence) or isinstance(bbox, (str, bytes)):
            continue
        if len(bbox) < 4:
            continue
        try:
            x1, y1, x2, y2 = (float(value) for value in bbox[:4])
        except (TypeError, ValueError):
            continue
        x1 = min(x2, x1)
        y1 = min(y2, y1)
        x2 = max(x2, x1)
        y2 = max(y2, y1)
        px1 = max(0, min(width_px - 1, int(round(x1 * scale_x))))
        py1 = max(0, min(height_px - 1, int(round(y1 * scale_y))))
        px2 = max(0, min(width_px - 1, int(round(x2 * scale_x))))
        py2 = max(0, min(height_px - 1, int(round(y2 * scale_y))))
        if px2 <= px1 or py2 <= py1:
            continue
        class_name = str(detection.get("class_name") or "inconnu")
        confidence = detection.get("confidence")
        try:
            confidence_value = float(confidence) if confidence is not None else None
        except (TypeError, ValueError):
            confidence_value = None
        color = CLASS_COLORS.get(class_name.lower(), CLASS_COLORS["default"])
        draw.rectangle([px1, py1, px2, py2], outline=color, width=stroke)
        text = (
            f"{class_name} {confidence_value:.2f}"
            if confidence_value is not None
            else class_name
        )
        text_box = draw.textbbox((0, 0), text, font=font)
        text_w = text_box[2] - text_box[0]
        text_h = text_box[3] - text_box[1]
        label_y = py1 - text_h - 6 if py1 - text_h - 6 >= 0 else py1 + 2
        draw.rectangle(
            [px1, label_y, px1 + text_w + 10, label_y + text_h + 6],
            fill=color,
        )
        draw.text(
            (px1 + 5, label_y + 2),
            text,
            fill="white",
            font=font,
        )
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@st.cache_data(ttl=300, max_entries=64, show_spinner=False)
def read_image_bytes(path: str) -> bytes | None:
    """Lit les octets d'une image pour affichage Streamlit."""
    try:
        return Path(path).read_bytes()
    except OSError:
        return None


def _numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in result.columns:
        if column == "epoch":
            continue
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return number


@st.cache_data(ttl=120, max_entries=4, show_spinner=False)
def training_runs(root: str | None = None) -> list[dict[str, Any]]:
    """Liste les runs Ultralytics contenant un ``results.csv``."""
    _, _, runs_dir = workspace_paths(root)
    if not runs_dir.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        results_path = run_dir / "results.csv"
        if not results_path.is_file():
            continue
        try:
            frame = pd.read_csv(results_path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        if frame.empty or "epoch" not in frame.columns:
            continue
        frame = _numeric_frame(frame)
        args = _load_yaml(run_dir / "args.yaml")
        map50_col = "metrics/mAP50(B)"
        map50_95_col = "metrics/mAP50-95(B)"
        precision_col = "metrics/precision(B)"
        recall_col = "metrics/recall(B)"
        if map50_95_col in frame.columns and frame[map50_95_col].notna().any():
            best_index = frame[map50_95_col].idxmax()
        else:
            best_index = frame.index[-1]
        best_row = frame.loc[best_index]
        final_row = frame.iloc[-1]
        time_series = frame["time"] if "time" in frame.columns else pd.Series(dtype=float)
        duration = _safe_float(time_series.max()) if len(time_series) else None
        try:
            updated_at = pd.Timestamp(
                results_path.stat().st_mtime, unit="s", tz="UTC"
            ).isoformat()
        except OSError:
            updated_at = ""
        seed = args.get("seed")
        runs.append(
            {
                "name": run_dir.name,
                "epochs_completed": int(len(frame)),
                "epochs_configured": args.get("epochs"),
                "best_epoch": int(best_row.get("epoch", best_index + 1)),
                "map50_95": _safe_float(best_row.get(map50_95_col)),
                "map50": _safe_float(best_row.get(map50_col)),
                "precision": _safe_float(best_row.get(precision_col)),
                "recall": _safe_float(best_row.get(recall_col)),
                "final_map50_95": _safe_float(final_row.get(map50_95_col)),
                "final_map50": _safe_float(final_row.get(map50_col)),
                "duration_seconds": duration,
                "duration_minutes": duration / 60 if duration is not None else None,
                "batch": args.get("batch"),
                "imgsz": args.get("imgsz"),
                "device": str(args.get("device")) if args.get("device") is not None else None,
                "model": basename_any(args.get("model")) or None,
                "optimizer": args.get("optimizer"),
                "seed": seed,
                "weights_best": (run_dir / "weights" / "best.pt").is_file(),
                "weights_last": (run_dir / "weights" / "last.pt").is_file(),
                "updated_at": updated_at,
                "run_dir": str(run_dir),
            }
        )
    runs.sort(key=lambda item: (item["updated_at"], item["name"]), reverse=True)
    return runs


@st.cache_data(ttl=120, max_entries=16, show_spinner=False)
def run_curves(run_name: str, root: str | None = None) -> pd.DataFrame:
    """Charge les courbes d'entraînement d'un run connu."""
    if not run_name or "/" in run_name or "\\" in run_name or run_name in {".", ".."}:
        return pd.DataFrame()
    _, _, runs_dir = workspace_paths(root)
    results_path = runs_dir / run_name / "results.csv"
    if not results_path.is_file():
        return pd.DataFrame()
    try:
        frame = pd.read_csv(results_path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return pd.DataFrame()
    return _numeric_frame(frame)


def _metric_from_raw(metrics: Mapping[str, Any], token: str) -> float | None:
    for key, value in metrics.items():
        if str(key).split("/")[-1] == token:
            return _safe_float(value)
    return None


_EVALUATION_PLOT_LABELS = {
    "confusion_matrix_normalized": "Matrice de confusion normalisée",
    "confusion_matrix": "Matrice de confusion",
    "BoxPR_curve": "Courbe précision-rappel",
    "BoxF1_curve": "Courbe F1",
    "BoxP_curve": "Courbe précision",
    "BoxR_curve": "Courbe rappel",
    "val_batch0_pred": "Prédictions validation (batch 0)",
    "val_batch1_pred": "Prédictions validation (batch 1)",
    "val_batch2_pred": "Prédictions validation (batch 2)",
    "val_batch0_labels": "Vérité terrain (batch 0)",
    "val_batch1_labels": "Vérité terrain (batch 1)",
    "val_batch2_labels": "Vérité terrain (batch 2)",
}


@st.cache_data(ttl=120, max_entries=4, show_spinner=False)
def evaluation_reports(root: str | None = None) -> list[dict[str, Any]]:
    """Charge les rapports JSON d'évaluation et leurs figures."""
    _, _, runs_dir = workspace_paths(root)
    evaluation_dir = runs_dir / "evaluation"
    if not evaluation_dir.is_dir():
        return []
    reports: list[dict[str, Any]] = []
    for report_path in sorted(evaluation_dir.glob("*.json")):
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, Mapping):
            continue
        raw_metrics = data.get("metrics")
        metrics = raw_metrics if isinstance(raw_metrics, Mapping) else {}
        config = data.get("config") if isinstance(data.get("config"), Mapping) else {}
        data_info = data.get("data") if isinstance(data.get("data"), Mapping) else {}
        model_info = data.get("model") if isinstance(data.get("model"), Mapping) else {}
        save_dir_name = basename_any(data.get("save_dir"))
        plots_dir = evaluation_dir / save_dir_name if save_dir_name else None
        if plots_dir is None or not plots_dir.is_dir():
            fallback = report_path.parent / report_path.stem
            plots_dir = fallback if fallback.is_dir() else None
        plots: list[dict[str, str]] = []
        if plots_dir is not None:
            order = {name: index for index, name in enumerate(_EVALUATION_PLOT_LABELS)}
            image_files = [
                item
                for item in plots_dir.iterdir()
                if item.is_file() and item.suffix.lower() in {".png", ".jpg", ".jpeg"}
            ]
            image_files.sort(
                key=lambda item: (order.get(item.stem, 999), item.name)
            )
            plots = [
                {
                    "name": item.stem,
                    "label": _EVALUATION_PLOT_LABELS.get(item.stem, item.stem),
                    "path": str(item),
                }
                for item in image_files
            ]
        reports.append(
            {
                "name": report_path.stem,
                "created_at": str(data.get("created_at", "")),
                "split": str(data_info.get("split", config.get("split", ""))),
                "model_name": basename_any(model_info.get("path")) or "—",
                "model_sha256": str(model_info.get("sha256", "")),
                "metrics_raw": {
                    str(key): _safe_float(value)
                    for key, value in metrics.items()
                },
                "maps": {
                    "map50_95": _metric_from_raw(metrics, "mAP50-95(B)"),
                    "map50": _metric_from_raw(metrics, "mAP50(B)"),
                    "precision": _metric_from_raw(metrics, "precision(B)"),
                    "recall": _metric_from_raw(metrics, "recall(B)"),
                    "fitness": _metric_from_raw(metrics, "fitness"),
                },
                "config": dict(config),
                "plots": plots,
                "plots_dir": str(plots_dir) if plots_dir else None,
                "report_path": str(report_path),
                "warnings": list(data.get("warnings") or []),
            }
        )
    reports.sort(key=lambda item: (item["created_at"], item["name"]), reverse=True)
    return reports


@st.cache_data(ttl=120, max_entries=4, show_spinner=False)
def prediction_reports(root: str | None = None) -> list[dict[str, Any]]:
    """Charge les rapports ``predictions.json`` et indexe les images rendues."""
    _, _, runs_dir = workspace_paths(root)
    predictions_dir = runs_dir / "predictions"
    if not predictions_dir.is_dir():
        return []
    reports: list[dict[str, Any]] = []
    for report_path in sorted(predictions_dir.glob("*/predictions.json")):
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, Mapping):
            continue
        raw_predictions = data.get("predictions")
        if not isinstance(raw_predictions, list):
            raw_predictions = []
        output_dir = report_path.parent
        config = data.get("config") if isinstance(data.get("config"), Mapping) else {}
        model_info = data.get("model") if isinstance(data.get("model"), Mapping) else {}
        images: list[dict[str, Any]] = []
        confidences: list[float] = []
        class_counts: dict[str, int] = {}
        class_confidences: dict[str, list[float]] = {}
        for item in raw_predictions:
            if not isinstance(item, Mapping):
                continue
            source_path = str(item.get("path", ""))
            filename = basename_any(source_path)
            rendered = output_dir / filename if filename else None
            detections: list[dict[str, Any]] = []
            raw_detections = item.get("detections")
            if isinstance(raw_detections, list):
                for detection in raw_detections:
                    if not isinstance(detection, Mapping):
                        continue
                    class_name = str(
                        detection.get("class_name")
                        or detection.get("class_id")
                        or "inconnu"
                    )
                    confidence = _safe_float(detection.get("confidence"))
                    if confidence is not None:
                        confidences.append(confidence)
                        class_confidences.setdefault(class_name, []).append(confidence)
                    class_counts[class_name] = class_counts.get(class_name, 0) + 1
                    detections.append(
                        {
                            "class_name": class_name,
                            "confidence": confidence,
                            "bbox_xyxy": detection.get("bbox_xyxy"),
                        }
                    )
            max_confidence = max(
                (
                    detection["confidence"]
                    for detection in detections
                    if detection["confidence"] is not None
                ),
                default=None,
            )
            images.append(
                {
                    "name": filename,
                    "source_path": source_path,
                    "rendered_path": (
                        str(rendered)
                        if rendered is not None and rendered.is_file()
                        else None
                    ),
                    "detections": detections,
                    "max_confidence": max_confidence,
                }
            )
        ordered_classes = dict(
            sorted(class_counts.items(), key=lambda pair: (-pair[1], pair[0]))
        )
        reports.append(
            {
                "name": output_dir.name,
                "created_at": str(data.get("created_at", "")),
                "images_count": int(data.get("count", len(images))),
                "images": images,
                "detections_count": len(confidences),
                "class_counts": ordered_classes,
                "confidences": confidences,
                "mean_confidence": (
                    sum(confidences) / len(confidences) if confidences else None
                ),
                "class_mean_confidence": {
                    name: sum(values) / len(values)
                    for name, values in class_confidences.items()
                    if values
                },
                "config": dict(config),
                "model_name": basename_any(model_info.get("path")) or "—",
                "model_sha256": str(model_info.get("sha256", "")),
                "source_name": basename_any(data.get("source")) or str(data.get("source", "")),
                "output_dir": str(output_dir),
                "report_path": str(report_path),
                "warnings": list(data.get("warnings") or []),
            }
        )
    reports.sort(key=lambda item: (item["created_at"], item["name"]), reverse=True)
    return reports


@st.cache_data(ttl=120, max_entries=4, show_spinner=False)
def experiment_records(root: str | None = None) -> list[dict[str, Any]]:
    """Charge les enregistrements JSON du tracker d'expériences."""
    _, _, runs_dir = workspace_paths(root)
    tracking_dir = runs_dir / "experiments"
    if not tracking_dir.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for record_path in sorted(tracking_dir.glob("*.json")):
        try:
            data = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, Mapping):
            continue
        run_info = data.get("run") if isinstance(data.get("run"), Mapping) else {}
        metrics = run_info.get("metrics") if isinstance(run_info.get("metrics"), Mapping) else {}
        best = metrics.get("best") if isinstance(metrics.get("best"), Mapping) else {}
        final = metrics.get("final") if isinstance(metrics.get("final"), Mapping) else {}
        git = data.get("git") if isinstance(data.get("git"), Mapping) else {}
        mlflow = data.get("mlflow") if isinstance(data.get("mlflow"), Mapping) else {}
        dataset = data.get("dataset") if isinstance(data.get("dataset"), Mapping) else {}
        duration = _safe_float(metrics.get("duration_seconds"))
        records.append(
            {
                "name": str(run_info.get("name") or record_path.stem),
                "logged_at": str(data.get("logged_at", "")),
                "commit": str(git.get("commit") or ""),
                "branch": str(git.get("branch") or ""),
                "dirty": bool(git.get("dirty", False)),
                "changed_files": git.get("changed_files"),
                "mlflow_status": str(mlflow.get("status") or "unknown"),
                "mlflow_run_id": mlflow.get("run_id"),
                "best_map50_95": _safe_float(best.get("map50_95")),
                "best_map50": _safe_float(best.get("map50")),
                "final_map50_95": _safe_float(final.get("map50_95")),
                "epochs_completed": metrics.get("epochs_completed"),
                "duration_seconds": duration,
                "dataset_yaml_sha256": str(dataset.get("data_yaml_sha256") or ""),
                "manifest_sha256": str(dataset.get("manifest_sha256") or ""),
                "record_path": str(record_path),
            }
        )
    records.sort(key=lambda item: (item["logged_at"], item["name"]), reverse=True)
    return records


@st.cache_data(ttl=120, max_entries=4, show_spinner=False)
def quality_summary(root: str | None = None) -> dict[str, Any]:
    """Résume les contrôles qualité produits par le pipeline vision."""
    _, _, runs_dir = workspace_paths(root)
    result: dict[str, Any] = {
        "audit": None,
        "review": None,
        "grouping": None,
        "anomalies_count": None,
    }
    audit_path = runs_dir / "dataset_audit" / "dataset_audit.json"
    if audit_path.is_file():
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            audit = None
        if isinstance(audit, Mapping):
            result["audit"] = {
                "is_valid": bool(audit.get("is_valid", False)),
                "errors": len(audit.get("errors") or []),
                "warnings": len(audit.get("warnings") or []),
            }
    review_path = runs_dir / "annotation_review" / "annotation_review_summary.json"
    if review_path.is_file():
        try:
            review = json.loads(review_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            review = None
        if isinstance(review, Mapping) and isinstance(review.get("stats"), Mapping):
            stats = review["stats"]
            result["review"] = {
                "total_items": int(stats.get("total_items") or 0),
                "geometric_anomalies": int(stats.get("geometric_anomalies") or 0),
                "empty_labels": int(stats.get("empty_labels") or 0),
                "images_scanned": int(stats.get("images_scanned") or 0),
            }
    grouping_path = runs_dir / "grouping_audit" / "grouping_report.json"
    if grouping_path.is_file():
        try:
            grouping = json.loads(grouping_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            grouping = None
        if isinstance(grouping, Mapping) and isinstance(grouping.get("stats"), Mapping):
            stats = grouping["stats"]
            result["grouping"] = {
                "conflicts_error": int(stats.get("conflicts_error") or 0),
                "conflicts_warning": int(stats.get("conflicts_warning") or 0),
                "review_items": int(stats.get("review_items") or 0),
                "source_groups_crossing_splits": int(
                    stats.get("source_groups_crossing_splits") or 0
                ),
            }
    anomalies_csv = runs_dir / "anomaly_audit" / "annotation_anomalies.csv"
    if anomalies_csv.is_file():
        try:
            with anomalies_csv.open("r", encoding="utf-8", errors="ignore") as handle:
                result["anomalies_count"] = max(
                    0, sum(1 for _ in handle) - 1
                )
        except OSError:
            pass
    return result


@st.cache_data(ttl=15, max_entries=2, show_spinner=False)
def service_health() -> list[dict[str, Any]]:
    """Interroge les services de la stack (sans faire échouer la page)."""
    backend = os.environ.get("BACKEND_API_URL", "http://localhost:8000").rstrip("/")
    mlflow_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", "http://localhost:5000"
    ).rstrip("/")
    prefect_api = os.environ.get(
        "PREFECT_API_URL", "http://localhost:4200/api"
    ).rstrip("/")
    definitions = [
        ("Backend API", "Django", backend, f"{backend}/healthz/"),
        ("MLflow", "Suivi d'expériences", mlflow_uri, f"{mlflow_uri}/health"),
        ("Prefect", "Orchestration", prefect_api, f"{prefect_api}/health"),
    ]
    results: list[dict[str, Any]] = []
    for name, role, base_url, probe in definitions:
        if not base_url.startswith(("http://", "https://")):
            results.append(
                {
                    "name": name,
                    "role": role,
                    "url": base_url,
                    "ok": None,
                    "detail": "URI non HTTP",
                }
            )
            continue
        try:
            response = requests.get(probe, timeout=1.5)
            ok = 200 <= response.status_code < 400
            detail = f"HTTP {response.status_code}"
        except requests.RequestException as exc:
            ok = False
            detail = type(exc).__name__
        results.append(
            {
                "name": name,
                "role": role,
                "url": base_url,
                "ok": ok,
                "detail": detail,
            }
        )
    return results
