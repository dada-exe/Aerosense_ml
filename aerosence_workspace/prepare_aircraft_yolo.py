
from pathlib import Path
from collections import Counter
from shutil import copy2
import math

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\USER\Desktop\Aerosense_ml"
)

SOURCE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "vision"
    / "Aircraft Damage Detection.yolov8"
)

DEST = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "vision"
    / "aircraft_damage_detection"
)

SPLITS = ("train", "valid", "test")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

CLASS_NAMES = {
    0: "crack",
    1: "dent"
}

report = Counter()


# ============================================================
# CONVERSION DES ANNOTATIONS
# ============================================================

def convert_annotation(line):
    parts = line.split()

    if len(parts) < 5:
        raise ValueError("Annotation trop courte")

    class_id = int(parts[0])
    values = [float(value) for value in parts[1:]]

    if class_id not in CLASS_NAMES:
        raise ValueError(f"Classe inconnue : {class_id}")

    if not all(math.isfinite(value) for value in values):
        raise ValueError("Valeur non finie")

    if not all(0 <= value <= 1 for value in values):
        raise ValueError("Coordonnée hors intervalle [0, 1]")

    # Format bounding box YOLO
    if len(values) == 4:
        xc, yc, width, height = values

        report["bbox_preserved"] += 1

    # Format segmentation polygonale YOLO
    elif len(values) >= 6 and len(values) % 2 == 0:
        xs = values[0::2]
        ys = values[1::2]

        xmin = min(xs)
        xmax = max(xs)
        ymin = min(ys)
        ymax = max(ys)

        xc = (xmin + xmax) / 2
        yc = (ymin + ymax) / 2
        width = xmax - xmin
        height = ymax - ymin

        report["polygon_converted"] += 1

    else:
        raise ValueError("Format d'annotation non reconnu")

    if width <= 0 or height <= 0:
        raise ValueError("Bounding box de dimension nulle")

    return (
        f"{class_id} "
        f"{xc:.10f} "
        f"{yc:.10f} "
        f"{width:.10f} "
        f"{height:.10f}"
    )


# ============================================================
# VALIDATION DES CHEMINS
# ============================================================

if not SOURCE.exists():
    raise FileNotFoundError(
        f"Dataset source introuvable : {SOURCE}"
    )

if not (SOURCE / "data.yaml").exists():
    raise FileNotFoundError("data.yaml introuvable")

print("SOURCE :", SOURCE)
print("DESTINATION :", DEST)


# ============================================================
# TRAITEMENT DES TROIS ENSEMBLES
# ============================================================

for split in SPLITS:

    print(f"\nTraitement : {split.upper()}")

    source_images = SOURCE / split / "images"
    source_labels = SOURCE / split / "labels"

    dest_images = DEST / split / "images"
    dest_labels = DEST / split / "labels"

    if not source_images.exists():
        raise FileNotFoundError(source_images)

    if not source_labels.exists():
        raise FileNotFoundError(source_labels)

    dest_images.mkdir(parents=True, exist_ok=True)
    dest_labels.mkdir(parents=True, exist_ok=True)

    images = sorted(
        path for path in source_images.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    labels = {
        path.stem: path
        for path in source_labels.glob("*.txt")
    }

    if len(labels) != len(images):
        raise ValueError(
            f"{split}: {len(images)} images "
            f"mais {len(labels)} fichiers labels"
        )

    for image_path in images:

        label_path = labels.get(image_path.stem)

        if label_path is None:
            raise FileNotFoundError(
                f"Label absent pour {image_path.name}"
            )

        output_lines = []

        content = label_path.read_text(
            encoding="utf-8"
        )

        for line_number, line in enumerate(
            content.splitlines(), start=1
        ):

            if not line.strip():
                continue

            try:
                converted = convert_annotation(line)
                output_lines.append(converted)

            except (ValueError, OverflowError) as error:
                raise ValueError(
                    f"Erreur dans {label_path}, "
                    f"ligne {line_number}: {error}"
                ) from error

        copy2(
            image_path,
            dest_images / image_path.name
        )

        output_label = dest_labels / f"{image_path.stem}.txt"

        output_label.write_text(
            "\n".join(output_lines)
            + ("\n" if output_lines else ""),
            encoding="utf-8"
        )

        report[f"{split}_images"] += 1
        report[f"{split}_annotations"] += len(output_lines)

    print(f"Images traitées : {len(images)}")


# ============================================================
# GENERATION DU DATA.YAML
# ============================================================

yaml_content = """path: .
train: train/images
val: valid/images
test: test/images

nc: 2
names:
  0: crack
  1: dent
"""

DEST.mkdir(parents=True, exist_ok=True)

(DEST / "data.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)


# ============================================================
# RAPPORT
# ============================================================

report_lines = [
    "AIRCRAFT DAMAGE DETECTION",
    "RAPPORT DE PREPARATION",
    "=" * 50,
    "",
    "Conversion des polygones en bounding boxes.",
    "Les bounding boxes originales sont conservees.",
    "",
]

for key, value in sorted(report.items()):
    report_lines.append(f"{key}: {value}")

report_path = DEST / "conversion_report.txt"

report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

print("\n" + "=" * 50)
print("PREPARATION TERMINEE")
print("=" * 50)

for key, value in sorted(report.items()):
    print(f"{key}: {value}")

print("\nDataset préparé :", DEST)
print("Rapport :", report_path)
