
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import hashlib
import csv
import re

from PIL import Image
import imagehash

ROOT = Path(r"C:\Users\USER\Desktop\Aerosense_ml")

DATASET = (
    ROOT / "data" / "processed"
    / "vision" / "aircraft_damage_detection"
)

OUTPUT_DIR = Path(__file__).parent / "aircraft_image_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

groups = defaultdict(list)

for split in ("train", "valid", "test"):
    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    for image in image_dir.iterdir():
        if not image.is_file():
            continue

        base = re.sub(
            r"\.rf\.[a-zA-Z0-9]+$",
            "",
            image.stem,
            flags=re.IGNORECASE
        )

        groups[base].append({
            "image": image,
            "label": label_dir / f"{image.stem}.txt",
            "split": split
        })

repeated = {
    base: files
    for base, files in groups.items()
    if len(files) > 1
}


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def label_hash(path):
    if not path.exists():
        return "MISSING"

    content = "\n".join(
        line.strip()
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


rows = []

for base, files in sorted(repeated.items()):

    cache = []

    for item in files:
        image_path = item["image"]

        with Image.open(image_path) as img:
            dimensions = f"{img.width}x{img.height}"
            phash = imagehash.phash(img)

        cache.append({
            **item,
            "sha256": sha256(image_path),
            "phash": phash,
            "dimensions": dimensions,
            "label_hash": label_hash(item["label"])
        })

    for a, b in combinations(cache, 2):
        distance = a["phash"] - b["phash"]

        rows.append({
            "base_name": base,
            "image_a": a["image"].name,
            "image_b": b["image"].name,
            "split_a": a["split"],
            "split_b": b["split"],
            "sha256_identical": a["sha256"] == b["sha256"],
            "phash_distance": distance,
            "dimensions_a": a["dimensions"],
            "dimensions_b": b["dimensions"],
            "labels_identical": (
                a["label_hash"] == b["label_hash"]
            ),
            "label_a_missing": a["label_hash"] == "MISSING",
            "label_b_missing": b["label_hash"] == "MISSING"
        })

output = OUTPUT_DIR / "repeated_image_comparison.csv"

with output.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys()) if rows else [
            "base_name"
        ]
    )
    writer.writeheader()
    writer.writerows(rows)

print("=" * 65)
print("COMPARAISON DES IMAGES AUX NOMS RÉPÉTÉS")
print("=" * 65)

print("Groupes répétés :", len(repeated))
print("Paires comparées :", len(rows))

print(
    "Fichiers strictement identiques :",
    sum(row["sha256_identical"] for row in rows)
)

print(
    "Paires avec pHash distance 0 :",
    sum(row["phash_distance"] == 0 for row in rows)
)

print(
    "Paires avec pHash distance <= 5 :",
    sum(row["phash_distance"] <= 5 for row in rows)
)

print(
    "Paires avec labels identiques :",
    sum(row["labels_identical"] for row in rows)
)

print("\nPaires les plus similaires :")

for row in sorted(
    rows,
    key=lambda x: x["phash_distance"]
)[:30]:
    print(
        f"{row['base_name']} | "
        f"distance={row['phash_distance']} | "
        f"SHA identique={row['sha256_identical']} | "
        f"labels identiques={row['labels_identical']}"
    )

print("\nRapport :", output)
