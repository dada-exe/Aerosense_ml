
from pathlib import Path
import csv
import shutil
import yaml

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT = Path(r"C:\Users\USER\Desktop\Aerosense_ml")

MANIFEST = Path(
    "aircraft_image_audit/optimized_grouped_split_manifest.csv"
)

SOURCE = PROJECT / "data/processed/vision/aircraft_damage_detection"

DESTINATION = (
    PROJECT / "data/processed/vision/aircraft_damage_detection_v2"
)

SPLITS = ("train", "valid", "test")

# --------------------------------------------------
# CHARGEMENT DU MANIFESTE
# --------------------------------------------------

with MANIFEST.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

if len(rows) != 3173:
    raise ValueError(f"Nombre inattendu d'images : {len(rows)}")

# Vérification des groupes
group_splits = {}

for row in rows:
    group = row["group_id"]
    split = row["new_split"]

    group_splits.setdefault(group, set()).add(split)

leaks = {
    group: splits
    for group, splits in group_splits.items()
    if len(splits) > 1
}

if leaks:
    raise RuntimeError(f"Fuite entre ensembles : {len(leaks)} groupes")

# --------------------------------------------------
# PRÉPARATION DES DOSSIERS
# --------------------------------------------------

for split in SPLITS:
    (DESTINATION / split / "images").mkdir(
        parents=True, exist_ok=True
    )
    (DESTINATION / split / "labels").mkdir(
        parents=True, exist_ok=True
    )

# --------------------------------------------------
# COPIE ET VALIDATION
# --------------------------------------------------

seen_names = set()
statistics = {
    split: {
        "images": 0,
        "cracks": 0,
        "dents": 0,
        "empty": 0,
    }
    for split in SPLITS
}

for row in rows:
    split = row["new_split"]

    if split not in SPLITS:
        raise ValueError(f"Split invalide : {split}")

    image_source = Path(row["image_path"])
    label_source = Path(row["label_path"])

    if not image_source.is_file():
        raise FileNotFoundError(image_source)

    if not label_source.is_file():
        raise FileNotFoundError(label_source)

    filename = image_source.name

    if filename.lower() in seen_names:
        raise RuntimeError(
            f"Nom d'image dupliqué : {filename}"
        )

    seen_names.add(filename.lower())

    image_destination = (
        DESTINATION / split / "images" / filename
    )

    label_destination = (
        DESTINATION / split / "labels" /
        f"{image_source.stem}.txt"
    )

    # Validation des annotations YOLO
    with label_source.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    if not lines:
        statistics[split]["empty"] += 1

    for line_number, line in enumerate(lines, start=1):
        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"Format incorrect : {label_source}, ligne {line_number}"
            )

        class_id = int(parts[0])

        if class_id not in (0, 1):
            raise ValueError(
                f"Classe incorrecte : {label_source}"
            )

        coords = [float(value) for value in parts[1:]]

        if not all(0 <= value <= 1 for value in coords):
            raise ValueError(
                f"Coordonnées hors limites : {label_source}"
            )

        x, y, width, height = coords

        if width <= 0 or height <= 0:
            raise ValueError(
                f"Dimensions invalides : {label_source}"
            )

        if x - width / 2 < -1e-6 or x + width / 2 > 1 + 1e-6:
            raise ValueError(f"Boîte hors image : {label_source}")

        if y - height / 2 < -1e-6 or y + height / 2 > 1 + 1e-6:
            raise ValueError(f"Boîte hors image : {label_source}")

        if class_id == 0:
            statistics[split]["cracks"] += 1
        else:
            statistics[split]["dents"] += 1

    shutil.copy2(image_source, image_destination)
    shutil.copy2(label_source, label_destination)

    statistics[split]["images"] += 1

# --------------------------------------------------
# GÉNÉRATION DU DATA.YAML
# --------------------------------------------------

data_config = {
    "path": DESTINATION.as_posix(),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": 2,
    "names": {
        0: "crack",
        1: "dent",
    },
}

with (DESTINATION / "data.yaml").open(
    "w", encoding="utf-8"
) as f:
    yaml.safe_dump(
        data_config,
        f,
        sort_keys=False,
        allow_unicode=True,
    )

# --------------------------------------------------
# RAPPORT
# --------------------------------------------------

print("\n" + "=" * 60)
print("DATASET YOLO V2 CONSTRUIT")
print("=" * 60)

for split, values in statistics.items():
    print(f"\n{split.upper()}")

    for key, value in values.items():
        print(f"{key:10s}: {value}")

print("\nTotal images :", sum(
    x["images"] for x in statistics.values()
))

print("Total fissures :", sum(
    x["cracks"] for x in statistics.values()
))

print("Total bosses :", sum(
    x["dents"] for x in statistics.values()
))

print("\nGroupes avec fuite :", len(leaks))
print("Configuration :", DESTINATION / "data.yaml")
print("\nConstruction terminée.")
