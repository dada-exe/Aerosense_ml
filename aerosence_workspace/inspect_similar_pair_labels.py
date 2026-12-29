
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import csv

ROOT = Path(
    r"C:\Users\USER\Desktop\Aerosense_ml\data\processed\vision\aircraft_damage_detection"
)

CSV_PATH = Path("aircraft_image_audit/repeated_image_comparison.csv")
OUTPUT = Path("aircraft_image_audit/focused_pair_review.jpg")

TARGETS = {
    "9WJFR_jpg",
    "cd_2608_7_jpg",
    "cd_2608_13_jpg",
}

CLASS_NAMES = {0: "crack", 1: "dent"}

with CSV_PATH.open(encoding="utf-8-sig", newline="") as f:
    pairs = list(csv.DictReader(f))

pairs = [p for p in pairs if p["base_name"] in TARGETS]

W, H = 700, 470
HEADER = 65
ROW_HEIGHT = H + HEADER
canvas = Image.new("RGB", (2 * W, len(pairs) * ROW_HEIGHT), "white")
draw = ImageDraw.Draw(canvas)

try:
    font = ImageFont.truetype("arial.ttf", 19)
except OSError:
    font = ImageFont.load_default()

def add_image(split, filename, x, y, title):
    image_path = ROOT / split / "images" / filename
    label_path = ROOT / split / "labels" / (Path(filename).stem + ".txt")

    draw.text((x, y), title, fill="black", font=font)

    if not image_path.exists():
        draw.text((x, y + 35), "IMAGE INTROUVABLE", fill="red")
        return

    image = Image.open(image_path).convert("RGB")
    original_w, original_h = image.size

    image.thumbnail((W - 20, H - 20))

    offset_x = x + (W - image.width) // 2
    offset_y = y + HEADER + (H - image.height) // 2

    canvas.paste(image, (offset_x, offset_y))

    if not label_path.exists():
        return

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue

        class_id = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:])

        x1 = offset_x + (cx - bw / 2) * image.width
        y1 = offset_y + (cy - bh / 2) * image.height
        x2 = offset_x + (cx + bw / 2) * image.width
        y2 = offset_y + (cy + bh / 2) * image.height

        name = CLASS_NAMES.get(class_id, str(class_id))
        color = "red" if class_id == 0 else "blue"

        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        draw.text((x1, max(offset_y, y1 - 22)), name, fill=color, font=font)

for index, pair in enumerate(pairs):
    y = index * ROW_HEIGHT

    draw.text(
        (10, y + 5),
        f"{pair['base_name']} | pHash: {pair['phash_distance']}",
        fill="black",
        font=font,
    )

    add_image(
        pair["split_a"], pair["image_a"],
        0, y, "IMAGE A"
    )

    add_image(
        pair["split_b"], pair["image_b"],
        W, y, "IMAGE B"
    )

canvas.save(OUTPUT, quality=95)
print(f"Planche sauvegardee : {OUTPUT.resolve()}")
