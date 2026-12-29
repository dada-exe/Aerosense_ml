
from pathlib import Path
from collections import defaultdict
import re

ROOT = Path(
    r"C:\Users\USER\Desktop\Aerosense_ml"
)

DATASET = (
    ROOT / "data" / "processed"
    / "vision" / "aircraft_damage_detection"
)

PATTERN = re.compile(
    r"^(\d+)_(\d+)_JPG_jpg\.rf\."
)

groups = defaultdict(
    lambda: defaultdict(list)
)

unmatched = []

for split in ("train", "valid", "test"):
    image_dir = DATASET / split / "images"

    for path in image_dir.glob("*"):
        if not path.is_file():
            continue

        match = PATTERN.match(path.name)

        if not match:
            unmatched.append((split, path.name))
            continue

        group_id = match.group(1)
        image_id = int(match.group(2))

        groups[group_id][split].append(image_id)

print("=" * 70)
print("ANALYSE DES GROUPES DE SOURCES POTENTIELS")
print("=" * 70)

print("Groupes au format attendu :", len(groups))
print("Fichiers hors format       :", len(unmatched))

cross_split = {
    group_id: splits
    for group_id, splits in groups.items()
    if sum(bool(splits[s]) for s in ("train", "valid", "test")) > 1
}

print("Groupes répartis entre plusieurs splits :", len(cross_split))

print("\nGROUPES REPARTIS ENTRE PLUSIEURS SPLITS")

for group_id, splits in sorted(
    cross_split.items(),
    key=lambda item: -sum(
        len(item[1][s]) for s in ("train", "valid", "test")
    )
)[:40]:

    print(f"\nGroupe {group_id}")

    for split in ("train", "valid", "test"):
        ids = sorted(splits[split])

        print(
            f"  {split:5} : {len(ids):2} images | "
            f"identifiants : {ids}"
        )

print("\nGROUPES AVEC 20 IMAGES OU PLUS")

for group_id, splits in sorted(groups.items()):
    all_ids = [
        image_id
        for split in ("train", "valid", "test")
        for image_id in splits[split]
    ]

    if len(all_ids) >= 20:
        print(
            f"{group_id:>5} : "
            f"{len(all_ids):2} images | "
            f"identifiants distincts : {len(set(all_ids)):2} | "
            f"min={min(all_ids):2} max={max(all_ids):2}"
        )

print("\nAnalyse terminée.")
