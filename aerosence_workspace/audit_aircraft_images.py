
from pathlib import Path
from collections import Counter
from PIL import Image, ImageStat
import hashlib
import csv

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

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

OUTPUT.mkdir(parents=True, exist_ok=True)

global_hashes = {}
rows = []

for split in SPLITS:

    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    print(f"\n{'=' * 55}")
    print(f"AUDIT : {split.upper()}")
    print("=" * 55)

    images = [
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]

    stats = Counter()

    for image_path in sorted(images):

        try:
            with Image.open(image_path) as image:
                image.verify()

            with Image.open(image_path) as image:
                image = image.convert("RGB")

                width, height = image.size
                grayscale = ImageStat.Stat(image).stddev
                is_grayscale = max(grayscale) - min(grayscale) < 2

            image_hash = hashlib.sha256(
                image_path.read_bytes()
            ).hexdigest()

            previous = global_hashes.get(image_hash)

            if previous:
                duplicate_status = (
                    f"DOUBLON avec {previous}"
                )
                stats["duplicates"] += 1
            else:
                duplicate_status = "unique"

            global_hashes[image_hash] = (
                f"{split}/{image_path.name}"
            )

            stats["valid_images"] += 1

            if width < 256 or height < 256:
                stats["low_resolution"] += 1

            if is_grayscale:
                stats["grayscale_images"] += 1

            label_path = label_dir / f"{image_path.stem}.txt"

            annotation_count = 0

            if label_path.exists():
                annotation_count = sum(
                    1 for line in label_path.read_text(
                        encoding="utf-8"
                    ).splitlines()
                    if line.strip()
                )

            rows.append({
                "split": split,
                "image": image_path.name,
                "width": width,
                "height": height,
                "grayscale": is_grayscale,
                "annotations": annotation_count,
                "duplicate": duplicate_status
            })

        except Exception as error:

            stats["unreadable_images"] += 1

            rows.append({
                "split": split,
                "image": image_path.name,
                "width": "",
                "height": "",
                "grayscale": "",
                "annotations": "",
                "duplicate": str(error)
            })

    print(f"Images trouvées       : {len(images)}")
    print(f"Images lisibles       : {stats['valid_images']}")
    print(f"Images basse résolution : {stats['low_resolution']}")
    print(f"Images niveaux de gris : {stats['grayscale_images']}")
    print(f"Doublons exacts       : {stats['duplicates']}")
    print(f"Images illisibles     : {stats['unreadable_images']}")


report_path = OUTPUT / "image_audit.csv"

with report_path.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "split",
            "image",
            "width",
            "height",
            "grayscale",
            "annotations",
            "duplicate"
        ]
    )

    writer.writeheader()
    writer.writerows(rows)

print("\n" + "=" * 55)
print("AUDIT TERMINE")
print("=" * 55)
print("Rapport :", report_path)
