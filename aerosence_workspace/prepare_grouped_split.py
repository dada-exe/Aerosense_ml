
from pathlib import Path
from collections import defaultdict
import csv
import re

from sklearn.model_selection import GroupShuffleSplit

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(
    r"C:\Users\USER\Desktop\Aerosense_ml\data\processed\vision\aircraft_damage_detection"
)

AUDIT_CSV = Path("aircraft_image_audit/perceptual_duplicates.csv")
OUTPUT = Path("aircraft_image_audit/grouped_split_manifest.csv")

SIMILARITY_THRESHOLD = 2
RANDOM_STATE = 42

SPLITS = ["train", "valid", "test"]


# ============================================================
# UNION-FIND : REGROUPEMENT DES IMAGES
# ============================================================

parent = {}


def find(x):
    parent.setdefault(x, x)

    if parent[x] != x:
        parent[x] = find(parent[x])

    return parent[x]


def union(a, b):
    ra = find(a)
    rb = find(b)

    if ra != rb:
        parent[rb] = ra


# ============================================================
# INVENTAIRE DES IMAGES
# ============================================================

images = []

for split in SPLITS:
    folder = ROOT / split / "images"

    for image_path in folder.iterdir():
        if not image_path.is_file():
            continue

        label_path = (
            ROOT / split / "labels" / f"{image_path.stem}.txt"
        )

        source_group = None

        match = re.match(
            r"^(\d+)_(\d+)_JPG_jpg\.rf\.",
            image_path.name,
            re.IGNORECASE
        )

        if match:
            source_group = f"aircraft_{match.group(1)}"

        key = str(image_path.resolve()).lower()
        find(key)

        images.append({
            "key": key,
            "image": image_path.name,
            "split_original": split,
            "image_path": str(image_path.resolve()),
            "label_path": str(label_path.resolve()),
            "source_group": source_group,
        })


# ============================================================
# REGROUPEMENT PAR IDENTIFIANT D'AERONEF
# ============================================================

source_groups = defaultdict(list)

for item in images:
    if item["source_group"]:
        source_groups[item["source_group"]].append(item["key"])

for members in source_groups.values():
    for key in members[1:]:
        union(members[0], key)


# ============================================================
# REGROUPEMENT PAR SIMILARITE PERCEPTUELLE
# ============================================================

path_lookup = {
    str(Path(item["image_path"]).resolve()).lower(): item["key"]
    for item in images
}

similar_pairs = 0
unmatched_pairs = 0

with AUDIT_CSV.open("r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if int(row["distance"]) > SIMILARITY_THRESHOLD:
            continue

        path_a = str(Path(row["path_a"]).resolve()).lower()
        path_b = str(Path(row["path_b"]).resolve()).lower()

        key_a = path_lookup.get(path_a)
        key_b = path_lookup.get(path_b)

        if key_a and key_b:
            union(key_a, key_b)
            similar_pairs += 1
        else:
            unmatched_pairs += 1


# ============================================================
# CONSTRUCTION DES GROUPES FINAUX
# ============================================================

groups = defaultdict(list)

for item in images:
    groups[find(item["key"])].append(item)

group_ids = {}

for index, members in enumerate(groups.values(), start=1):
    group_id = f"group_{index:04d}"

    for item in members:
        group_ids[item["key"]] = group_id


# ============================================================
# SEPARATION SANS CHEVAUCHEMENT DES GROUPES
# ============================================================

X = list(range(len(images)))
group_labels = [group_ids[item["key"]] for item in images]

# 70 % train, 30 % temporaire
splitter_1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=RANDOM_STATE
)

train_idx, temporary_idx = next(
    splitter_1.split(X, groups=group_labels)
)

# 15 % validation, 15 % test
temporary_groups = [
    group_labels[i] for i in temporary_idx
]

splitter_2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=RANDOM_STATE
)

valid_relative, test_relative = next(
    splitter_2.split(
        temporary_idx,
        groups=temporary_groups
    )
)

assignments = {}

for i in train_idx:
    assignments[i] = "train"

for i in valid_relative:
    assignments[temporary_idx[i]] = "valid"

for i in test_relative:
    assignments[temporary_idx[i]] = "test"


# ============================================================
# VALIDATION ET EXPORT
# ============================================================

rows = []

for index, item in enumerate(images):
    label_path = Path(item["label_path"])

    if not label_path.exists():
        raise FileNotFoundError(
            f"Label manquant : {label_path}"
        )

    class_counts = defaultdict(int)

    with label_path.open("r", encoding="utf-8") as file:
        for line in file:
            parts = line.split()

            if not parts:
                continue

            class_id = int(parts[0])

            if class_id not in (0, 1):
                raise ValueError(
                    f"Classe invalide : {label_path} -> {class_id}"
                )

            class_counts[class_id] += 1

    rows.append({
        "image": item["image"],
        "original_split": item["split_original"],
        "new_split": assignments[index],
        "group_id": group_ids[item["key"]],
        "source_group": item["source_group"] or "",
        "crack_count": class_counts[0],
        "dent_count": class_counts[1],
        "image_path": item["image_path"],
        "label_path": item["label_path"],
    })


OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)


# ============================================================
# RAPPORT
# ============================================================

print("\n" + "=" * 60)
print("RECONSTRUCTION DES GROUPES - AEROSENSE ML")
print("=" * 60)

print(f"Images : {len(images)}")
print(f"Groupes finaux : {len(groups)}")
print(f"Paires similaires utilisées : {similar_pairs}")
print(f"Paires non retrouvées : {unmatched_pairs}")

for split in SPLITS:
    selected = [r for r in rows if r["new_split"] == split]

    print(f"\n{split.upper()}")
    print(f"Images : {len(selected)}")
    print(f"Groupes : {len(set(r['group_id'] for r in selected))}")
    print(f"Cracks : {sum(r['crack_count'] for r in selected)}")
    print(f"Dents : {sum(r['dent_count'] for r in selected)}")
    print(f"Images sans annotation : {sum(r['crack_count'] == 0 and r['dent_count'] == 0 for r in selected)}")

# Vérification : un groupe ne doit jamais apparaître
# dans plusieurs nouveaux ensembles.
group_splits = defaultdict(set)

for row in rows:
    group_splits[row["group_id"]].add(row["new_split"])

leakage = {
    group: splits
    for group, splits in group_splits.items()
    if len(splits) > 1
}

print("\n" + "=" * 60)
print("VERIFICATION DE FUITE ENTRE LES ENSEMBLES")
print("=" * 60)
print(f"Groupes répartis sur plusieurs ensembles : {len(leakage)}")

print(f"\nManifest créé : {OUTPUT.resolve()}")
