
from pathlib import Path
from itertools import combinations
from collections import Counter
from PIL import Image, ImageOps
import imagehash
import csv
import time

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\USER\Desktop\Aerosense_ml"
)

DATASET = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "vision"
    / "aircraft_damage_detection"
)

OUTPUT = Path(__file__).parent / "aircraft_image_audit"

SPLITS = ("train", "valid", "test")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# Distance de Hamming sur un hash de 64 bits
MAX_DISTANCE = 10
STRONG_THRESHOLD = 6

# ============================================================
# CALCUL DES HASHES
# ============================================================

def calculate_hash(image_path):

    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

        return imagehash.phash(image, hash_size=8)


def load_dataset():

    records = []

    print("CALCUL DES HASHES PERCEPTUELS")
    print("=" * 60)

    for split in SPLITS:

        image_dir = DATASET / split / "images"

        images = sorted(
            path for path in image_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(f"\n{split.upper()} : {len(images)} images")

        for index, image_path in enumerate(images, start=1):

            try:
                perceptual_hash = calculate_hash(image_path)

                records.append({
                    "split": split,
                    "filename": image_path.name,
                    "path": str(image_path),
                    "hash": int(str(perceptual_hash), 16)
                })

            except Exception as error:
                print(
                    f"ERREUR : {image_path.name} -> {error}"
                )

        print(f"Hashes calculés : {len(images)} fichiers attendus")

    return records


# ============================================================
# COMPARAISON DES HASHES
# ============================================================

def hamming_distance(hash_a, hash_b):
    return (hash_a ^ hash_b).bit_count()


def compare_images(records):

    results = []

    total_pairs = len(records) * (len(records) - 1) // 2

    print("\n" + "=" * 60)
    print("COMPARAISON DES IMAGES")
    print("=" * 60)

    print(f"Images analysées : {len(records)}")
    print(f"Paires à comparer : {total_pairs:,}")

    start = time.time()

    for index, (a, b) in enumerate(
        combinations(records, 2), start=1
    ):

        distance = hamming_distance(a["hash"], b["hash"])

        if distance <= MAX_DISTANCE:

            if distance <= STRONG_THRESHOLD:
                classification = "SIMILARITE_FORTE"
            else:
                classification = "A_VERIFIER"

            results.append({
                "split_a": a["split"],
                "image_a": a["filename"],
                "split_b": b["split"],
                "image_b": b["filename"],
                "distance": distance,
                "classification": classification,
                "path_a": a["path"],
                "path_b": b["path"]
            })

        if index % 500000 == 0:
            print(
                f"Progression : {index:,}/{total_pairs:,}"
            )

    elapsed = time.time() - start

    print(f"\nTemps de comparaison : {elapsed:.2f} secondes")

    return results


# ============================================================
# EXPORT CSV
# ============================================================

def export_results(results):

    OUTPUT.mkdir(parents=True, exist_ok=True)

    report_path = OUTPUT / "perceptual_duplicates.csv"

    fields = [
        "split_a",
        "image_a",
        "split_b",
        "image_b",
        "distance",
        "classification",
        "path_a",
        "path_b"
    ]

    with report_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(
            sorted(results, key=lambda x: x["distance"])
        )

    return report_path


# ============================================================
# RAPPORT CONSOLE
# ============================================================

def print_summary(records, results):

    print("\n" + "=" * 60)
    print("RAPPORT DES SIMILARITES")
    print("=" * 60)

    print(f"Images analysées : {len(records)}")
    print(f"Paires suspectes : {len(results)}")

    strong = [
        item for item in results
        if item["distance"] <= STRONG_THRESHOLD
    ]

    review = [
        item for item in results
        if item["distance"] > STRONG_THRESHOLD
    ]

    print(f"Similarités fortes (0-6) : {len(strong)}")
    print(f"À vérifier (7-10)        : {len(review)}")

    cross_split = [
        item for item in results
        if item["split_a"] != item["split_b"]
    ]

    print(
        f"Paires entre ensembles : {len(cross_split)}"
    )

    if cross_split:
        print("\nCORRESPONDANCES ENTRE ENSEMBLES :")

        for item in sorted(
            cross_split,
            key=lambda x: x["distance"]
        ):
            print(
                f"[{item['distance']:2}] "
                f"{item['split_a']}/{item['image_a']} "
                f"<-> "
                f"{item['split_b']}/{item['image_b']}"
            )

    else:
        print("\nAucune paire inter-ensembles suspecte.")

    counts = Counter(
        item["distance"] for item in results
    )

    print("\nDISTRIBUTION DES DISTANCES :")

    for distance in sorted(counts):
        print(f"Distance {distance:2} : {counts[distance]}")


# ============================================================
# EXECUTION
# ============================================================

if not DATASET.exists():
    raise FileNotFoundError(DATASET)

records = load_dataset()

if len(records) < 2:
    raise RuntimeError("Pas assez d'images à comparer.")

results = compare_images(records)

report_path = export_results(results)

print_summary(records, results)

print("\n" + "=" * 60)
print("AUDIT TERMINE")
print("=" * 60)
print("Rapport CSV :", report_path)
