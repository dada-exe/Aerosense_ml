"""Fonctions de formatage partagées par les pages Streamlit."""

from __future__ import annotations

from typing import Any

SPLIT_LABELS = {
    "train": "Entraînement",
    "valid": "Validation",
    "test": "Test",
}


def format_int(value: Any) -> str:
    """Formate un entier avec des espaces comme séparateur de milliers."""
    try:
        number = int(round(float(value)))
    except (TypeError, ValueError):
        return "—"
    return f"{number:,}".replace(",", " ")


def format_metric(value: Any, digits: int = 3) -> str:
    """Formate une métrique flottante, ou un tiret si absente."""
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def format_percent(value: Any, digits: int = 1) -> str:
    """Formate un ratio [0, 1] en pourcentage."""
    if value is None:
        return "—"
    try:
        return f"{float(value) * 100:.{digits}f} %"
    except (TypeError, ValueError):
        return "—"


def format_duration(seconds: Any) -> str:
    """Formate une durée en secondes de façon lisible."""
    if seconds is None:
        return "—"
    try:
        total = float(seconds)
    except (TypeError, ValueError):
        return "—"
    if total < 60:
        return f"{total:.0f} s"
    if total < 3600:
        return f"{total / 60:.1f} min"
    hours = int(total // 3600)
    minutes = int((total % 3600) // 60)
    return f"{hours} h {minutes:02d} min"


def format_bytes(size: Any) -> str:
    """Formate une taille en octets de façon lisible."""
    try:
        number = float(size)
    except (TypeError, ValueError):
        return "—"
    if number < 1024:
        return f"{int(number)} o"
    if number < 1024 * 1024:
        return f"{number / 1024:.1f} Ko"
    return f"{number / (1024 * 1024):.1f} Mo"


def split_label(split: str) -> str:
    """Retourne le libellé français d'un split."""
    return SPLIT_LABELS.get(str(split), str(split))
