
from pathlib import Path
import csv
import math

from PIL import Image, ImageOps, ImageDraw

ROOT = Path(
    r"C:\Users\USER\Desktop\Aerosense_ml"
)

DATASET = (
    ROOT / "data" / "processed"
    / "vision" / "aircraft_damage_detection"
)

AUDIT = (
    Path(__file__).parent
    / "aircraft_image_audit"
)

REPORT = AUDIT / "cross_split_verification.csv"
OUTPUT = AUDIT / "cross_split_contact_sheets"

OUTPUT.mkdir(parents=True, exist_ok=True)

MAX_PAIRS = 40
THUMB_W = 420
THUMB_H = 300
LABEL_H = 65
COLS = 2

with REPORT.open(
    encoding="utf-8-sig",
    newline=""
) as f:
    pairs = list(csv.DictReader(f))

# Priorité aux distances pHash nulles,
# puis aux autres distances les plus faibles.
pairs.sort(
    key=lambda p: int(p["phash_distance"])
)

pairs = pairs[:MAX_PAIRS]

for page in range(math.ceil(len(pairs) / 8)):
    selected = pairs[page * 8:(page + 1) * 8]

    rows = len(selected)

    canvas = Image.new(
        "RGB",
        (COLS * THUMB_W, rows * (THUMB_H + LABEL_H)),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    for i, pair in enumerate(selected):
        row = i

        images = [
            (
                pair["split_a"],
                pair["image_a"]
            ),
            (
                pair["split_b"],
                pair["image_b"]
            )
        ]

        for col, (split, filename) in enumerate(images):
            path = (
                DATASET / split / "images" / filename
            )

            x = col * THUMB_W
            y = row * (THUMB_H + LABEL_H)

            try:
                with Image.open(path) as im:
                    im = ImageOps.exif_transpose(im)
                    im = im.convert("RGB")
                    im.thumbnail((THUMB_W - 20, THUMB_H - 20))

                    canvas.paste(
                        im,
                        (
                            x + (THUMB_W - im.width) // 2,
                            y + (THUMB_H - im.height) // 2
                        )
                    )

                label = f"{split} | {filename[:42]}"

            except Exception as e:
                label = f"ERREUR : {e}"

            draw.text(
                (x + 8, y + THUMB_H),
                label,
                fill="black"
            )

        draw.text(
            (8, row * (THUMB_H + LABEL_H) + 4),
            f"Paire {page * 8 + i + 1} | "
            f"Distance pHash : {pair['phash_distance']}",
            fill="red"
        )

    output_file = OUTPUT / f"comparison_{page + 1}.jpg"

    canvas.save(output_file, quality=92)

    print("Créé :", output_file)

print("\nComparaison terminée.")
