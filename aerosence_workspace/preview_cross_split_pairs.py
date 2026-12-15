
from pathlib import Path
import csv
from PIL import Image, ImageDraw, ImageFont

CSV_PATH = Path("aircraft_image_audit/perceptual_duplicates.csv")
OUTPUT = Path("aircraft_image_audit/cross_split_previews")
OUTPUT.mkdir(parents=True, exist_ok=True)

PAIRS_PER_DISTANCE = 6
THUMB_W, THUMB_H = 205, 140
TILE_W, TILE_H = 440, 185
COLS = 2

try:
    FONT = ImageFont.truetype("arial.ttf", 11)
except OSError:
    FONT = ImageFont.load_default()


def load_image(path):
    try:
        image = Image.open(path).convert("RGB")
        image.thumbnail((THUMB_W, THUMB_H), Image.Resampling.LANCZOS)
        return image
    except Exception as exc:
        print(f"Image illisible : {path} ({exc})")
        return None


def create_sheet(rows, split_name):
    tiles = []

    for distance in (0, 2):
        selected = [
            row for row in rows
            if int(row["distance"]) == distance
        ]

        selected.sort(key=lambda r: (r["image_a"], r["image_b"]))
        tiles.extend(selected[:PAIRS_PER_DISTANCE])

    if not tiles:
        print(f"Aucune paire pour {split_name}")
        return

    sheet_rows = (len(tiles) + COLS - 1) // COLS

    sheet = Image.new(
        "RGB",
        (COLS * TILE_W, sheet_rows * TILE_H),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for index, pair in enumerate(tiles):
        x = (index % COLS) * TILE_W
        y = (index // COLS) * TILE_H

        img_a = load_image(pair["path_a"])
        img_b = load_image(pair["path_b"])

        if img_a:
            sheet.paste(img_a, (x + 5, y + 5))

        if img_b:
            sheet.paste(img_b, (x + 220, y + 5))

        draw.text(
            (x + 5, y + 150),
            f"Distance pHash : {pair['distance']}",
            fill="black",
            font=FONT
        )

        draw.text(
            (x + 5, y + 165),
            f"A: {pair['image_a'][:48]}",
            fill="blue",
            font=FONT
        )

        draw.text(
            (x + 220, y + 165),
            f"B: {pair['image_b'][:48]}",
            fill="blue",
            font=FONT
        )

    output = OUTPUT / f"{split_name}.jpg"
    sheet.save(output, quality=92)
    print(f"Créé : {output} ({len(tiles)} paires)")


with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as file:
    all_rows = list(csv.DictReader(file))

strong = [
    row for row in all_rows
    if row["split_a"] != row["split_b"]
    and int(row["distance"]) <= 2
]

train_test = [
    row for row in strong
    if row["split_a"] == "train"
    and row["split_b"] == "test"
]

train_valid = [
    row for row in strong
    if row["split_a"] == "train"
    and row["split_b"] == "valid"
]

print("Paires Train/Test :", len(train_test))
print("Paires Train/Validation :", len(train_valid))

create_sheet(train_test, "train_test")
create_sheet(train_valid, "train_valid")

print("\nInspection visuelle prête.")
