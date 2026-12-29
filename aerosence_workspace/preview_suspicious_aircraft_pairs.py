
from pathlib import Path
import csv
import math

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"C:\Users\USER\Desktop\Aerosense_ml")

AUDIT = (
    Path(__file__).parent
    / "aircraft_image_audit"
)

CSV_PATH = AUDIT / "repeated_image_comparison.csv"

OUTPUT = AUDIT / "suspicious_pairs_preview.jpg"

DATASET = (
    ROOT / "data" / "processed"
    / "vision" / "aircraft_damage_detection"
)

PAIR_LIMIT = 5
IMAGE_WIDTH = 480
IMAGE_HEIGHT = 320


def load_font(size=15):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def draw_annotations(image, label_path):
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)

    if not label_path.exists():
        return image

    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    for line in lines:
        parts = line.split()

        if len(parts) < 5:
            continue

        try:
            class_id = int(parts[0])
            values = list(map(float, parts[1:]))

            if len(values) == 4:
                cx, cy, w, h = values

                x1 = (cx - w / 2) * image.width
                y1 = (cy - h / 2) * image.height
                x2 = (cx + w / 2) * image.width
                y2 = (cy + h / 2) * image.height

                color = "red" if class_id == 0 else "lime"

                draw.rectangle(
                    (x1, y1, x2, y2),
                    outline=color,
                    width=3
                )

                draw.text(
                    (x1, max(0, y1 - 18)),
                    "crack" if class_id == 0 else "dent",
                    fill=color
                )

        except (ValueError, IndexError):
            continue

    return image


with CSV_PATH.open(
    newline="",
    encoding="utf-8-sig"
) as f:
    pairs = list(csv.DictReader(f))

pairs = [
    pair for pair in pairs
    if int(pair["phash_distance"]) <= PAIR_LIMIT
]

pairs.sort(key=lambda p: int(p["phash_distance"]))

if not pairs:
    raise RuntimeError("Aucune paire trouvée.")

font = load_font()
small_font = load_font(11)

cell_width = IMAGE_WIDTH * 2
cell_height = IMAGE_HEIGHT + 75

columns = 1
rows = len(pairs)

sheet = Image.new(
    "RGB",
    (cell_width, rows * cell_height),
    "white"
)

draw = ImageDraw.Draw(sheet)

for index, pair in enumerate(pairs):
    y = index * cell_height

    draw.text(
        (10, y + 5),
        f"{pair['base_name']} | "
        f"pHash={pair['phash_distance']} | "
        f"labels_identiques={pair['labels_identical']}",
        fill="black",
        font=font
    )

    for col, key in enumerate(("image_a", "image_b")):
        split = pair[f"split_{'a' if col == 0 else 'b'}"]
        filename = pair[key]

        image_path = DATASET / split / "images" / filename
        label_path = DATASET / split / "labels" / f"{image_path.stem}.txt"

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        image = draw_annotations(image, label_path)
        image.thumbnail((IMAGE_WIDTH, IMAGE_HEIGHT))

        x = col * IMAGE_WIDTH
        image_y = y + 35

        sheet.paste(image, (x, image_y))

        draw.text(
            (x + 5, image_y + IMAGE_HEIGHT + 5),
            filename[:75],
            fill="black",
            font=small_font
        )

sheet.save(OUTPUT, quality=92)

print("Paires affichées :", len(pairs))
print("Planche générée :", OUTPUT)
