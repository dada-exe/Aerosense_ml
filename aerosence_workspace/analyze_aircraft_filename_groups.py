
# from pathlib import Path
# from collections import defaultdict, Counter
# import re

# ROOT = Path(
#     r"C:\Users\USER\Desktop\Aerosense_ml"
# )

# DATASET = (
#     ROOT / "data" / "processed"
#     / "vision" / "aircraft_damage_detection"
# )

# groups = defaultdict(Counter)
# examples = defaultdict(list)

# for split in ("train", "valid", "test"):
#     image_dir = DATASET / split / "images"

#     for path in image_dir.glob("*"):
#         if not path.is_file():
#             continue

#         match = re.match(r"^(\d+)_", path.name)

#         if not match:
#             continue

#         prefix = match.group(1)

#         groups[prefix][split] += 1

#         if len(examples[prefix]) < 5:
#             examples[prefix].append(path.name)

# print("=" * 65)
# print("ANALYSE DES GROUPES DE FICHIERS")
# print("=" * 65)

# print("Nombre de préfixes :", len(groups))

# cross_split = {}

# for prefix, counts in groups.items():
#     present = [
#         split for split in ("train", "valid", "test")
#         if counts[split] > 0
#     ]

#     if len(present) > 1:
#         cross_split[prefix] = counts

# print("Préfixes présents dans plusieurs splits :", len(cross_split))

# print("\n20 GROUPES LES PLUS IMPORTANTS")

# for prefix, counts in sorted(
#     groups.items(),
#     key=lambda item: sum(item[1].values()),
#     reverse=True
# )[:20]:
#     print(
#         f"{prefix:>5} | "
#         f"train={counts['train']:>3} "
#         f"valid={counts['valid']:>3} "
#         f"test={counts['test']:>3} "
#         f"total={sum(counts.values()):>3}"
#     )

# print("\nEXEMPLES DE NOMS")

# for prefix in list(groups)[:15]:
#     print(f"\nPréfixe {prefix}")
#     for name in examples[prefix]:
#         print(" ", name)

# print("\nAnalyse terminée.")



from pathlib import Path
from collections import defaultdict, Counter
import re
import csv

ROOT = Path(r"C:\Users\USER\Desktop\Aerosense_ml")

DATASET = (
    ROOT / "data" / "processed"
    / "vision" / "aircraft_damage_detection"
)

OUTPUT_DIR = (
    Path(__file__).parent / "aircraft_image_audit"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

groups = defaultdict(list)

for split in ("train", "valid", "test"):
    image_dir = DATASET / split / "images"

    for image in image_dir.iterdir():
        if not image.is_file():
            continue

        # Enlever uniquement le suffixe Roboflow.
        base = re.sub(
            r"\.rf\.[a-zA-Z0-9]+$",
            "",
            image.stem,
            flags=re.IGNORECASE
        )

        groups[base].append({
            "filename": image.name,
            "split": split,
            "path": str(image)
        })

repeated = {
    base: files
    for base, files in groups.items()
    if len(files) > 1
}

print("=" * 65)
print("AUDIT DES GROUPES PAR NOM DE BASE")
print("=" * 65)

print("Images analysées :", sum(map(len, groups.values())))
print("Noms de base distincts :", len(groups))
print("Groupes répétés :", len(repeated))

split_conflicts = 0
total_images_repeated = 0

for base, files in repeated.items():
    splits = Counter(item["split"] for item in files)
    total_images_repeated += len(files)

    if len(splits) > 1:
        split_conflicts += 1

print("Images dans des groupes répétés :", total_images_repeated)
print("Groupes présents dans plusieurs splits :", split_conflicts)

output = OUTPUT_DIR / "filename_groups.csv"

with output.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)

    writer.writerow([
        "base_name",
        "filename",
        "split",
        "group_size",
        "splits"
    ])

    for base, files in sorted(repeated.items()):
        splits = Counter(item["split"] for item in files)

        for item in files:
            writer.writerow([
                base,
                item["filename"],
                item["split"],
                len(files),
                dict(splits)
            ])

print("\nGROUPES RÉPÉTÉS")

for base, files in sorted(repeated.items()):
    print(f"\n{base} ({len(files)} images)")

    for item in files:
        print(
            f"  [{item['split']:5}] "
            f"{item['filename']}"
        )

print("\nCSV :", output)
