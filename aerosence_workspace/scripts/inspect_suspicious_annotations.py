
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import csv

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data" / "processed" / "vision" / "aircraft_damage_detection_v2"
OUTPUT = ROOT / "runs" / "vision" / "annotation_audit_indexed"

TARGETS = {
    "train": "02-fiberglass-cracks",
    "valid": "4NRWU7AUXNKFPOSDMWQK3LP2ZE_jpg.rf.9fzjNMR0TT8NGgWP0DhK",
}

COLORS = {
    0: (255, 50, 50),    # crack
    1: (40, 180, 255),   # dent
}

def find_image(split, keyword):
    folder = DATASET / split / "images"
    matches = [
        p for p in folder.iterdir()
        if p.is_file() and keyword.lower() in p.stem.lower()
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"{split}: {len(matches)} image(s) trouvée(s) pour '{keyword}' : "
            f"{[p.name for p in matches]}"
        )

    return matches[0]

def load_annotations(label_path):
    annotations = []

    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        values = line.split()

        if len(values) != 5:
            print(f"Annotation ignorée, ligne {line_number}: {line}")
            continue

        cls = int(float(values[0]))
        x, y, w, h = map(float, values[1:])

        annotations.append({
            "class": cls,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
        })

    return annotations

def inspect(split, keyword):
    image_path = find_image(split, keyword)
    label_path = DATASET / split / "labels" / f"{image_path.stem}.txt"

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    annotations = load_annotations(label_path)

    destination = OUTPUT / split / image_path.stem
    destination.mkdir(parents=True, exist_ok=True)

    font = ImageFont.load_default()

    # Image globale avec numéros
    overview = image.copy()
    draw = ImageDraw.Draw(overview)

    csv_rows = []

    for index, ann in enumerate(annotations, start=1):
        cls = ann["class"]
        color = COLORS.get(cls, (255, 255, 0))

        x1 = (ann["x"] - ann["w"] / 2) * width
        y1 = (ann["y"] - ann["h"] / 2) * height
        x2 = (ann["x"] + ann["w"] / 2) * width
        y2 = (ann["y"] + ann["h"] / 2) * height

        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        draw.text((x1, max(0, y1 - 14)), str(index), fill=color, font=font)

        # Crop autour de chaque annotation
        margin_x = max(30, int((x2 - x1) * 0.5))
        margin_y = max(30, int((y2 - y1) * 0.5))

        cx1 = max(0, int(x1 - margin_x))
        cy1 = max(0, int(y1 - margin_y))
        cx2 = min(width, int(x2 + margin_x))
        cy2 = min(height, int(y2 + margin_y))

        crop = image.crop((cx1, cy1, cx2, cy2))
        crop_draw = ImageDraw.Draw(crop)
        crop_draw.rectangle(
            (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1),
            outline=color,
            width=3,
        )

        crop.save(destination / f"box_{index:02d}_class_{cls}.jpg")

        csv_rows.append({
            "box_id": index,
            "class_id": cls,
            "class_name": "crack" if cls == 0 else "dent",
            "x_center": ann["x"],
            "y_center": ann["y"],
            "width": ann["w"],
            "height": ann["h"],
            "pixel_width": round(x2 - x1, 2),
            "pixel_height": round(y2 - y1, 2),
        })

    overview.save(destination / "overview_numbered.jpg")

    with (destination / "annotations.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=csv_rows[0].keys())
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\nImage : {image_path.name}")
    print(f"Annotations : {len(annotations)}")
    print(f"Dimensions : {width} x {height}")
    print(f"Résultats : {destination}")

if __name__ == "__main__":
    for split, keyword in TARGETS.items():
        inspect(split, keyword)
