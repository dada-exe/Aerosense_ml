from pathlib import Path
from collections import Counter
import math

ROOT = Path("data/raw/vision/Aircraft Damage Detection.yolov8")
CLASS_NAMES = {0: "crack", 1: "dent"}

def validate_line(line):
    parts = line.split()

    if len(parts) < 5:
        return None, "too_few_values"

    try:
        class_id = int(parts[0])
        values = [float(x) for x in parts[1:]]
    except ValueError:
        return None, "non_numeric"

    if class_id not in CLASS_NAMES:
        return None, "unknown_class"

    if not all(math.isfinite(v) for v in values):
        return None, "non_finite"

    if not all(0 <= v <= 1 for v in values):
        return None, "coordinate_out_of_range"

    if len(values) == 4:
        if values[2] <= 0 or values[3] <= 0:
            return None, "invalid_bbox_dimensions"
        return ("bbox", class_id), None

    if len(values) >= 6 and len(values) % 2 == 0:
        points = list(zip(values[0::2], values[1::2]))

        if len(points) < 3:
            return None, "too_few_polygon_points"

        area = abs(sum(
            points[i][0] * points[(i + 1) % len(points)][1]
            - points[(i + 1) % len(points)][0] * points[i][1]
            for i in range(len(points))
        )) / 2

        if area <= 1e-12:
            return None, "zero_area_polygon"

        return ("polygon", class_id), None

    return None, "unexpected_number_of_values"


for split in ("train", "valid", "test"):
    label_dir = ROOT / split / "labels"

    print(f"\n{'=' * 55}\n{split.upper()}\n{'=' * 55}")

    formats = Counter()
    errors = Counter()
    examples = []

    for path in sorted(label_dir.glob("*.txt")):
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), 1
        ):
            result, error = validate_line(line)

            if error:
                errors[error] += 1
                if len(examples) < 10:
                    examples.append(
                        f"{path.name}:{line_number} -> {error}"
                    )
            else:
                formats[result] += 1

    for (format_name, class_id), count in sorted(formats.items()):
        print(f"{format_name:8} | {CLASS_NAMES[class_id]:8} | {count}")

    print("\nErreurs :")
    if not errors:
        print("Aucune")
    else:
        for name, count in errors.items():
            print(f"{name}: {count}")

    print("\nExemples d'erreurs :")
    for example in examples:
        print(example)
