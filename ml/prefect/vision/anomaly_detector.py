
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from itertools import combinations
import csv

from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_NAMES = {
    0: "crack",
    1: "dent",
}


@dataclass
class Annotation:
    image: str
    split: str
    box_id: int
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    width_px: float
    height_px: float
    area_ratio: float
    aspect_ratio: float


@dataclass
class Anomaly:
    split: str
    image: str
    box_id: str
    class_name: str
    anomaly_type: str
    value: float
    threshold: float
    severity: str
    recommendation: str


class AnnotationAnomalyDetector:

    def __init__(
        self,
        dataset_path: str | Path,
        min_area_ratio: float = 0.001,
        min_side_px: float = 16,
        max_aspect_ratio: float = 8,
        overlap_threshold: float = 0.50,
        duplicate_threshold: float = 0.85,
    ):
        self.dataset_path = Path(dataset_path)

        self.min_area_ratio = min_area_ratio
        self.min_side_px = min_side_px
        self.max_aspect_ratio = max_aspect_ratio
        self.overlap_threshold = overlap_threshold
        self.duplicate_threshold = duplicate_threshold

        self.anomalies: list[Anomaly] = []

    def _load_annotations(self, split: str) -> dict[str, list[Annotation]]:

        image_dir = self.dataset_path / split / "images"
        label_dir = self.dataset_path / split / "labels"

        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(
                f"Dossiers images/labels introuvables pour {split}"
            )

        images = {
            image.stem: image
            for image in image_dir.iterdir()
            if image.suffix.lower() in IMAGE_EXTENSIONS
        }

        annotations = {}

        for stem, image_path in images.items():

            label_path = label_dir / f"{stem}.txt"

            if not label_path.exists():
                continue

            with Image.open(image_path) as image:
                image_width, image_height = image.size

            boxes = []

            lines = label_path.read_text(
                encoding="utf-8-sig"
            ).splitlines()

            for box_id, line in enumerate(lines, start=1):

                parts = line.split()

                if len(parts) != 5:
                    continue

                try:
                    class_id = int(parts[0])
                    x_center, y_center, width, height = map(
                        float, parts[1:]
                    )
                except ValueError:
                    continue

                if class_id not in CLASS_NAMES:
                    continue

                if width <= 0 or height <= 0:
                    continue

                x1 = x_center - width / 2
                y1 = y_center - height / 2
                x2 = x_center + width / 2
                y2 = y_center + height / 2

                width_px = width * image_width
                height_px = height * image_height

                area_ratio = width * height

                aspect_ratio = max(
                    width / height,
                    height / width,
                )

                boxes.append(
                    Annotation(
                        image=stem,
                        split=split,
                        box_id=box_id,
                        class_id=class_id,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        width_px=width_px,
                        height_px=height_px,
                        area_ratio=area_ratio,
                        aspect_ratio=aspect_ratio,
                    )
                )

            annotations[stem] = boxes

        return annotations

    @staticmethod
    def _iou(a: Annotation, b: Annotation) -> float:

        x_left = max(a.x1, b.x1)
        y_top = max(a.y1, b.y1)
        x_right = min(a.x2, b.x2)
        y_bottom = min(a.y2, b.y2)

        intersection_width = max(0, x_right - x_left)
        intersection_height = max(0, y_bottom - y_top)

        intersection = (
            intersection_width * intersection_height
        )

        area_a = (
            (a.x2 - a.x1) * (a.y2 - a.y1)
        )

        area_b = (
            (b.x2 - b.x1) * (b.y2 - b.y1)
        )

        union = area_a + area_b - intersection

        return intersection / union if union > 0 else 0

    def _add(
        self,
        annotation: Annotation,
        anomaly_type: str,
        value: float,
        threshold: float,
        recommendation: str,
    ):

        self.anomalies.append(
            Anomaly(
                split=annotation.split,
                image=annotation.image,
                box_id=str(annotation.box_id),
                class_name=CLASS_NAMES[annotation.class_id],
                anomaly_type=anomaly_type,
                value=round(value, 6),
                threshold=threshold,
                severity="review",
                recommendation=recommendation,
            )
        )

    def analyze_split(self, split: str):

        annotations = self._load_annotations(split)

        for image_name, boxes in annotations.items():

            # Analyse individuelle des boîtes
            for box in boxes:

                if box.area_ratio < self.min_area_ratio:
                    self._add(
                        box,
                        "very_small_area",
                        box.area_ratio,
                        self.min_area_ratio,
                        "Vérifier si cette annotation correspond à un dommage réel.",
                    )

                min_side = min(
                    box.width_px,
                    box.height_px,
                )

                if min_side < self.min_side_px:
                    self._add(
                        box,
                        "very_small_dimension",
                        min_side,
                        self.min_side_px,
                        "Vérifier la visibilité et la précision de la boîte.",
                    )

                if box.aspect_ratio > self.max_aspect_ratio:
                    self._add(
                        box,
                        "extreme_aspect_ratio",
                        box.aspect_ratio,
                        self.max_aspect_ratio,
                        "Vérifier si la boîte englobe une fissure ou une trace trop large.",
                    )

            # Analyse des chevauchements entre boîtes
            for box_a, box_b in combinations(boxes, 2):

                iou = self._iou(box_a, box_b)

                if iou < self.overlap_threshold:
                    continue

                same_class = (
                    box_a.class_id == box_b.class_id
                )

                anomaly_type = (
                    "possible_duplicate"
                    if same_class and iou >= self.duplicate_threshold
                    else "high_overlap"
                )

                recommendation = (
                    "Vérifier si les deux boîtes représentent le même dommage."
                    if anomaly_type == "possible_duplicate"
                    else "Vérifier si le chevauchement est légitime."
                )

                self.anomalies.append(
                    Anomaly(
                        split=split,
                        image=image_name,
                        box_id=f"{box_a.box_id}-{box_b.box_id}",
                        class_name=(
                            CLASS_NAMES[box_a.class_id]
                            if same_class
                            else "mixed"
                        ),
                        anomaly_type=anomaly_type,
                        value=round(iou, 6),
                        threshold=(
                            self.duplicate_threshold
                            if anomaly_type == "possible_duplicate"
                            else self.overlap_threshold
                        ),
                        severity="review",
                        recommendation=recommendation,
                    )
                )

        return len(self.anomalies)

    def analyze_dataset(self):

        self.anomalies.clear()

        for split in ("train", "valid", "test"):
            self.analyze_split(split)

        return self.anomalies

    def export_csv(
        self,
        output_path: str | Path,
    ):

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fieldnames = [
            "split",
            "image",
            "box_id",
            "class_name",
            "anomaly_type",
            "value",
            "threshold",
            "severity",
            "recommendation",
        ]

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            for anomaly in self.anomalies:
                writer.writerow(anomaly.__dict__)

        return output_path
