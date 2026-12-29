
from pathlib import Path
from collections import defaultdict, Counter
import csv
import re

ROOT = Path(
    r"C:\Users\USER\Desktop\Aerosense_ml"
)

DATASET = (
    ROOT / "data" / "processed"
    / "vision" / "aircraft_damage_detection"
)

PATTERN = re.compile(r"^(\d+)_(\d+)_JPG_jpg\.rf\.")

groups = defaultdict(lambda: {
    "images": 0,
    "crack": 0,
    "dent": 0,
    "empty": 0,
    "missing_labels": 0,
    "splits": Counter(),
})

unmatched = []

for split in ("train", "valid", "test"):
    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    for image in image_dir.iterdir():
        if not image.is_file():
            continue

        match = PATTERN.match(image.name)

        if match:
            group_id = f"group_{match.group(1)}"
        else:
            # Ne pas fusionner arbitrairement les fichiers
            # dont le nom ne suit pas le format reconnu.
            group_id = f"individual_{split}_{image.stem}"
            unmatched.append(image.name)

        record = groups[group_id]
        record["images"] += 1
        record["splits"][split] += 1

        label = label_dir / f"{image.stem}.txt"

        if not label.exists():
            record["missing_labels"] += 1
            continue

        lines = [
            line.strip()
            for line in label.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        if not lines:
            record["empty"] += 1
            continue

        for line in lines:
            parts = line.split()

            try:
                class_id = int(parts[0])
            except (ValueError, IndexError):
                continue

            if class_id == 0:
                record["crack"] += 1
            elif class_id == 1:
                record["dent"] += 1

print("=" * 65)
print("AUDIT DES CLASSES PAR GROUPE")
print("=" * 65)

print("Groupes identifiés :", sum(
    key.startswith("group_") for key in groups
))

print("Images hors format :", len(unmatched))
print("Groupes individuels :", sum(
    key.startswith("individual_") for key in groups
))

totals = Counter()

for record in groups.values():
    totals["images"] += record["images"]
    totals["crack"] += record["crack"]
    totals["dent"] += record["dent"]
    totals["empty"] += record["empty"]
    totals["missing"] += record["missing_labels"]

print("\nTOTAL DATASET")
for key, value in totals.items():
    print(f"{key:18}: {value}")

print("\nGROUPES SANS L'UNE DES DEUX CLASSES")

for group_id, record in sorted(groups.items()):
    if record["crack"] == 0 or record["dent"] == 0:
        print(
            f"{group_id:25} "
            f"images={record['images']:2} "
            f"crack={record['crack']:4} "
            f"dent={record['dent']:4}"
        )

print("\nREPARTITION PAR SPLIT D'ORIGINE")

for group_id, record in sorted(groups.items()):
    if group_id.startswith("group_"):
        splits = record["splits"]
        present = [
            s for s in ("train", "valid", "test")
            if splits[s]
        ]

        if len(present) > 1:
            print(
                f"{group_id:20} "
                f"crack={record['crack']:4} "
                f"dent={record['dent']:4} "
                f"splits={dict(splits)}"
            )

output = (
    Path(__file__).parent
    / "aircraft_image_audit"
    / "group_class_audit.csv"
)

with output.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)

    writer.writerow([
        "group_id",
        "images",
        "crack_objects",
        "dent_objects",
        "empty_labels",
        "missing_labels",
        "train_images",
        "valid_images",
        "test_images",
    ])

    for group_id, record in sorted(groups.items()):
        splits = record["splits"]

        writer.writerow([
            group_id,
            record["images"],
            record["crack"],
            record["dent"],
            record["empty"],
            record["missing_labels"],
            splits["train"],
            splits["valid"],
            splits["test"],
        ])

print("\nRapport CSV :", output)
print("Audit terminé.")
