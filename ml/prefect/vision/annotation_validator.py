
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import math


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

CLASS_NAMES = {
    0: "crack",
    1: "dent",
}


@dataclass
class ValidationIssue:
    file: str
    line: Optional[int]
    code: str
    message: str
    severity: str = "error"


@dataclass
class ValidationReport:
    split: str
    images: int = 0
    labels: int = 0
    annotations: int = 0
    valid_annotations: int = 0
    empty_labels: int = 0
    missing_labels: int = 0
    orphan_labels: int = 0
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not any(
            issue.severity == "error"
            for issue in self.issues
        )


class AnnotationValidator:
    def __init__(
        self,
        dataset_path: str | Path,
        class_names: Optional[dict[int, str]] = None,
    ):
        self.dataset_path = Path(dataset_path)
        self.class_names = class_names or CLASS_NAMES

    def _validate_line(
        self,
        line: str,
        file_name: str,
        line_number: int,
    ) -> tuple[bool, Optional[ValidationIssue]]:

        parts = line.split()

        if len(parts) != 5:
            return False, ValidationIssue(
                file_name,
                line_number,
                "invalid_format",
                "Une annotation YOLO bbox doit contenir 5 valeurs."
            )

        try:
            class_value = float(parts[0])
            values = [float(value) for value in parts[1:]]
        except ValueError:
            return False, ValidationIssue(
                file_name,
                line_number,
                "non_numeric",
                "Présence d'une valeur non numérique."
            )

        if not math.isfinite(class_value) or not class_value.is_integer():
            return False, ValidationIssue(
                file_name,
                line_number,
                "invalid_class_id",
                "L'identifiant de classe doit être un entier fini."
            )

        class_id = int(class_value)

        if class_id not in self.class_names:
            return False, ValidationIssue(
                file_name,
                line_number,
                "unknown_class",
                f"Classe inconnue : {class_id}."
            )

        if not all(math.isfinite(value) for value in values):
            return False, ValidationIssue(
                file_name,
                line_number,
                "non_finite",
                "Coordonnée NaN ou infinie."
            )

        x_center, y_center, width, height = values

        if not all(0 <= value <= 1 for value in values):
            return False, ValidationIssue(
                file_name,
                line_number,
                "coordinate_out_of_range",
                "Les coordonnées doivent être comprises entre 0 et 1."
            )

        if width <= 0 or height <= 0:
            return False, ValidationIssue(
                file_name,
                line_number,
                "invalid_dimensions",
                "Largeur et hauteur doivent être positives."
            )

        if (
            x_center - width / 2 < -1e-6
            or y_center - height / 2 < -1e-6
            or x_center + width / 2 > 1 + 1e-6
            or y_center + height / 2 > 1 + 1e-6
        ):
            return False, ValidationIssue(
                file_name,
                line_number,
                "bbox_out_of_image",
                "La boîte dépasse les limites de l'image."
            )

        return True, None

    def validate_split(self, split: str) -> ValidationReport:
        split_path = self.dataset_path / split
        image_dir = split_path / "images"
        label_dir = split_path / "labels"

        report = ValidationReport(split=split)

        if not image_dir.is_dir():
            raise FileNotFoundError(
                f"Dossier images introuvable : {image_dir}"
            )

        if not label_dir.is_dir():
            raise FileNotFoundError(
                f"Dossier labels introuvable : {label_dir}"
            )

        images = {
            path.stem: path
            for path in image_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        }

        labels = {
            path.stem: path
            for path in label_dir.glob("*.txt")
        }

        report.images = len(images)
        report.labels = len(labels)

        missing = set(images) - set(labels)
        orphan = set(labels) - set(images)

        report.missing_labels = len(missing)
        report.orphan_labels = len(orphan)

        for stem in sorted(missing):
            report.issues.append(ValidationIssue(
                stem,
                None,
                "missing_label",
                "Image sans fichier label.",
                "warning",
            ))

        for stem in sorted(orphan):
            report.issues.append(ValidationIssue(
                labels[stem].name,
                None,
                "orphan_label",
                "Fichier label sans image correspondante.",
            ))

        for stem, label_path in labels.items():
            if stem not in images:
                continue

            content = label_path.read_text(
                encoding="utf-8-sig"
            ).splitlines()

            non_empty_lines = [
                (number, line)
                for number, line in enumerate(content, 1)
                if line.strip()
            ]

            if not non_empty_lines:
                report.empty_labels += 1
                continue

            for line_number, line in non_empty_lines:
                report.annotations += 1

                valid, issue = self._validate_line(
                    line,
                    label_path.name,
                    line_number,
                )

                if valid:
                    report.valid_annotations += 1
                elif issue:
                    report.issues.append(issue)

        return report

    def validate_dataset(self) -> list[ValidationReport]:
        return [
            self.validate_split(split)
            for split in ("train", "valid", "test")
        ]


def print_report(report: ValidationReport) -> None:
    print(f"\n{'=' * 55}")
    print(f"AUDIT DU SPLIT : {report.split.upper()}")
    print(f"{'=' * 55}")

    print(f"Images                 : {report.images}")
    print(f"Fichiers labels        : {report.labels}")
    print(f"Annotations            : {report.annotations}")
    print(f"Annotations valides    : {report.valid_annotations}")
    print(f"Labels vides           : {report.empty_labels}")
    print(f"Labels manquants       : {report.missing_labels}")
    print(f"Labels orphelins       : {report.orphan_labels}")

    errors = [
        issue for issue in report.issues
        if issue.severity == "error"
    ]

    warnings = [
        issue for issue in report.issues
        if issue.severity == "warning"
    ]

    print(f"\nErreurs : {len(errors)}")
    print(f"Avertissements : {len(warnings)}")

    for issue in report.issues[:20]:
        location = (
            f"{issue.file}:{issue.line}"
            if issue.line is not None
            else issue.file
        )

        print(
            f"[{issue.severity.upper()}] "
            f"{location} - {issue.code}: {issue.message}"
        )
