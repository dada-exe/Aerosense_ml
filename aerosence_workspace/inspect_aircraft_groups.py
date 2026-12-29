
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(
    r"C:\Users\USER\Desktop\Aerosense_ml\data\processed\vision\aircraft_damage_detection"
)

OUTPUT = Path("aircraft_image_audit/group_previews")
OUTPUT.mkdir(parents=True, exist_ok=True)

TARGET_GROUPS = {"31", "32", "36", "100", "211"}

SPLITS = ["train", "valid", "test"]
CELL_W, CELL_H = 220, 190
COLS = 5

def get_classes(split, image_name):
    label = ROOT / split / "labels" / (Path(image_name).stem + ".txt")

    if not label.exists():
        return "NO LABEL"

    classes = []
    for line in label.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            classes.append({"0": "crack", "1": "dent"}.get(parts[0], "?"))

    if not classes:
        return "BACKGROUND"

    return ", ".join(classes)

try:
    font = ImageFont.truetype("arial.ttf", 11)
except OSError:
    font = ImageFont.load_default()

for group_id in sorted(TARGET_GROUPS, key=int):
    images = []

    for split in SPLITS:
        folder = ROOT / split / "images"

        for path in folder.glob("*"):
            if not path.is_file():
                continue

            import re
            match = re.match(r"^(\d+)_(\d+)_JPG_jpg\.rf\.", path.name)

            if match and match.group(1) == group_id:
                images.append((split, path))

    rows = (len(images) + COLS - 1) // COLS

    sheet = Image.new(
        "RGB",
        (COLS * CELL_W, max(1, rows) * CELL_H),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, (split, path) in enumerate(images):
        x = (i % COLS) * CELL_W
        y = (i // COLS) * CELL_H

        image = Image.open(path).convert("RGB")
        image.thumbnail((CELL_W - 10, 145))

        px = x + (CELL_W - image.width) // 2
        py = y + 5

        sheet.paste(image, (px, py))

        classes = get_classes(split, path.name)
        title = f"{split} | {path.stem[:20]}"
        draw.text((x + 4, y + 153), title, fill="black", font=font)
        draw.text((x + 4, y + 170), classes[:32], fill="blue", font=font)

    output_file = OUTPUT / f"group_{group_id}.jpg"
    sheet.save(output_file, quality=90)

    print(f"{group_id}: {len(images)} images -> {output_file}")

print("\nInspection des groupes terminee.")
