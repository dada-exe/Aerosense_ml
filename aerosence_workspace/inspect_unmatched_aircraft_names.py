
from pathlib import Path
from collections import defaultdict
import re
import csv

ROOT = Path(r"C:\Users\USER\Desktop\Aerosense_ml")

DATASET = (
    ROOT / "data" / "processed"
    / "vision" / "aircraft_damage_detection"
)

OUTPUT = (
    Path(__file__).parent
    / "aircraft_image_audit"
    / "unmatched_filename_audit.csv"
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

pattern = re.compile(r"^(\d+)_(\d+)_JPG_jpg\.rf\.")

records = []

for split in ("train", "valid", "test"):
    image_dir = DATASET / split / "images"

    for image in image_dir.iterdir():
        if not image.is_file():
            continue

        match = pattern.match(image.name)

        if match:
            continue

        # Retirer uniquement le suffixe Roboflow,
        # sans supposer que le reste est un identifiant fiable.
        stem = image.stem
        normalized = re.sub(
            r"\.rf\.[a-zA-Z0-9]+$",
            "",
            stem,
            flags=re.IGNORECASE
        )

        records.append({
            "split": split,
            "filename": image.name,
            "stem": stem,
            "normalized_stem": normalized,
            "prefix_before_rf": stem.split(".rf.")[0]
        })

with OUTPUT.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "split",
            "filename",
            "stem",
            "normalized_stem",
            "prefix_before_rf"
        ]
    )

    writer.writeheader()
    writer.writerows(records)

print("Images non reconnues :", len(records))
print("Rapport :", OUTPUT)

print("\nEXEMPLES DE NOMS NON RECONNUS")

for record in records[:40]:
    print(record["filename"])
