from pathlib import Path
from collections import Counter

ROOT = Path("data/raw/vision/Aircraft Damage Detection.yolov8")

for split in ("train", "valid", "test"):
    label_dir = ROOT / split / "labels"

    print(f"\n{'=' * 55}")
    print(f"{split.upper()}")
    print("=" * 55)

    formats = Counter()
    examples = []

    for path in label_dir.glob("*.txt"):
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), 1
        ):
            parts = line.split()

            if len(parts) == 5:
                formats["detection_bbox"] += 1
            elif len(parts) >= 7 and len(parts) % 2 == 1:
                formats["segmentation_polygon"] += 1
            else:
                formats["other_or_suspicious"] += 1

            if len(parts) != 5 and len(examples) < 8:
                examples.append(
                    (path.name, line_number, len(parts), line[:180])
                )

    print("Répartition des formats :")
    for name, count in formats.items():
        print(f"  {name}: {count}")

    print("\nExemples de lignes différentes du format bbox :")
    for name, number, size, content in examples:
        print(f"\nFichier : {name}")
        print(f"Ligne : {number}")
        print(f"Nombre de valeurs : {size}")
        print(f"Contenu : {content}")
