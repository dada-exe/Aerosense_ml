"""Utilitaires de fabrication de datasets YOLO synthétiques pour les tests."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Sequence

from PIL import Image


def create_yolo_dataset(
    root: Path,
    spec: Mapping[str, Sequence[tuple[str, Sequence[str]]]],
    *,
    image_size: tuple[int, int] = (64, 64),
) -> Path:
    """Crée un dataset YOLO minimal.

    ``spec`` associe un split à une liste de tuples
    ``(nom_fichier_image, lignes_annotation)``.
    """
    for split, entries in spec.items():
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for filename, lines in entries:
            Image.new("RGB", image_size, (120, 120, 120)).save(
                image_dir / filename
            )
            stem = Path(filename).stem
            content = "\n".join(lines)
            if content:
                content += "\n"
            (label_dir / f"{stem}.txt").write_text(content, encoding="utf-8")
    return root


def ensure_split_dirs(root: Path, splits: Sequence[str]) -> None:
    for split in splits:
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)


def write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path
