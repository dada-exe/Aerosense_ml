from pathlib import Path
from collections import Counter

ROOT = Path("data/raw/vision/Aircraft Damage Detection.yolov8")

CLASS_NAMES = {
    0: "crack",
    1: "dent",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in ("train", "valid", "test"):
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    print(f"\n{'=' * 55}")
    print(f"ENSEMBLE : {split.upper()}")
    print("=" * 55)

    if not image_dir.exists() or not label_dir.exists():
        print("Dossier images ou labels introuvable.")
        continue

    images = {
        p.stem for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }

    labels = {
        p.stem: p for p in label_dir.glob("*.txt")
    }

    counts = Counter()
    invalid = []
    empty = []
    orphan_labels = set(labels) - images
    missing_labels = images - set(labels)

    for stem, path in labels.items():
        if stem not in images:
            continue

        lines = path.read_text(encoding="utf-8").splitlines()

        if not lines:
            empty.append(path.name)
            continue

        for line_number, line in enumerate(lines, 1):
            parts = line.split()

            try:
                if len(parts) != 5:
                    raise ValueError("5 valeurs attendues")

                class_id = int(parts[0])
                box = [float(x) for x in parts[1:]]

                if class_id not in CLASS_NAMES:
                    raise ValueError(f"Classe inconnue : {class_id}")

                if not all(0 <= x <= 1 for x in box):
                    raise ValueError("Coordonnées hors de [0, 1]")

                if box[2] <= 0 or box[3] <= 0:
                    raise ValueError("Largeur ou hauteur nulle")

                counts[class_id] += 1

            except ValueError as exc:
                invalid.append(
                    f"{path.name}, ligne {line_number}: {exc}"
                )

    print(f"Images                 : {len(images)}")
    print(f"Fichiers labels         : {len(labels)}")
    print(f"Images sans label       : {len(missing_labels)}")
    print(f"Labels orphelins        : {len(orphan_labels)}")
    print(f"Labels vides            : {len(empty)}")

    print("\nNombre de boîtes par classe :")
    for class_id, name in CLASS_NAMES.items():
        print(f"  {name:10s}: {counts[class_id]}")

    print(f"\nAnnotations invalides : {len(invalid)}")
    for item in invalid[:10]:
        print("  ", item)

    if orphan_labels:
        print("\nExemples de labels orphelins :")
        for name in sorted(orphan_labels)[:10]:
            print("  ", name)

    if missing_labels:
        print("\nExemples d'images sans label :")
        for name in sorted(missing_labels)[:10]:
            print("  ", name)
