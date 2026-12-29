
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont
import random
import math

# ============================================================
# CONFIGURATION
# ============================================================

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

OUTPUT = Path(__file__).parent / "aircraft_yolo_preview"

SPLITS = ("train", "valid", "test")

CLASS_NAMES = {
    0: "CRACK",
    1: "DENT"
}

CLASS_COLORS = {
    0: (255, 60, 60),
    1: (30, 160, 255)
}

SAMPLES_PER_CLASS = 3
MAX_WIDTH = 480
MAX_HEIGHT = 360
SEED = 42

random.seed(SEED)


# ============================================================
# CHARGEMENT DES POLICES
# ============================================================

try:
    FONT = ImageFont.truetype("arial.ttf", 16)
    SMALL_FONT = ImageFont.truetype("arial.ttf", 13)
except OSError:
    FONT = ImageFont.load_default()
    SMALL_FONT = ImageFont.load_default()


# ============================================================
# LECTURE DES ANNOTATIONS YOLO
# ============================================================

def read_labels(label_path):

    objects = []

    for line in label_path.read_text(
        encoding="utf-8"
    ).splitlines():

        if not line.strip():
            continue

        values = line.split()

        class_id = int(values[0])

        xc, yc, width, height = map(
            float, values[1:]
        )

        objects.append({
            "class_id": class_id,
            "xc": xc,
            "yc": yc,
            "width": width,
            "height": height
        })

    return objects


# ============================================================
# SELECTION DES IMAGES
# ============================================================

def select_samples(split):

    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    candidates = defaultdict(list)

    for label_path in label_dir.glob("*.txt"):

        image_path = next(
            (
                image_dir / f"{label_path.stem}{ext}"
                for ext in (
                    ".jpg", ".jpeg", ".png",
                    ".bmp", ".webp"
                )
                if (image_dir / f"{label_path.stem}{ext}").exists()
            ),
            None
        )

        if image_path is None:
            continue

        objects = read_labels(label_path)

        classes_present = {
            obj["class_id"] for obj in objects
        }

        for class_id in classes_present:
            candidates[class_id].append(
                (image_path, label_path)
            )

    selected = {}

    for class_id in CLASS_NAMES:

        items = candidates[class_id].copy()
        random.shuffle(items)

        selected[class_id] = items[:SAMPLES_PER_CLASS]

    # Éviter d'afficher deux fois la même image
    unique = {}

    for class_id in CLASS_NAMES:
        for image_path, label_path in selected[class_id]:
            unique[image_path] = label_path

    return list(unique.items())


# ============================================================
# DESSIN DES BOUNDING BOXES
# ============================================================

def annotate_image(image_path, label_path):

    image = Image.open(image_path).convert("RGB")

    original_width, original_height = image.size

    objects = read_labels(label_path)

    for obj in objects:

        class_id = obj["class_id"]

        xc = obj["xc"]
        yc = obj["yc"]
        width = obj["width"]
        height = obj["height"]

        x1 = (xc - width / 2) * original_width
        y1 = (yc - height / 2) * original_height
        x2 = (xc + width / 2) * original_width
        y2 = (yc + height / 2) * original_height

        color = CLASS_COLORS[class_id]

        draw = ImageDraw.Draw(image)

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=max(2, original_width // 400)
        )

        label = CLASS_NAMES[class_id]

        draw.text(
            (x1, max(0, y1 - 20)),
            label,
            fill=color,
            font=FONT
        )

    image.thumbnail((MAX_WIDTH, MAX_HEIGHT))

    return image, len(objects)


# ============================================================
# GENERATION DES PLANCHES
# ============================================================

def generate_contact_sheet(split):

    samples = select_samples(split)

    if not samples:
        print(f"Aucun échantillon trouvé pour {split}")
        return

    columns = 2
    rows = math.ceil(len(samples) / columns)

    cell_width = MAX_WIDTH + 20
    cell_height = MAX_HEIGHT + 65

    sheet = Image.new(
        "RGB",
        (columns * cell_width, rows * cell_height),
        (245, 245, 245)
    )

    draw = ImageDraw.Draw(sheet)

    for index, (image_path, label_path) in enumerate(samples):

        image, object_count = annotate_image(
            image_path,
            label_path
        )

        x = (index % columns) * cell_width + 10
        y = (index // columns) * cell_height + 35

        sheet.paste(image, (x, y))

        draw.text(
            (x, y - 25),
            image_path.name[:45],
            fill=(20, 20, 20),
            font=FONT
        )

        draw.text(
            (x, y + MAX_HEIGHT + 5),
            f"Split: {split.upper()} | Objets: {object_count}",
            fill=(50, 50, 50),
            font=SMALL_FONT
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT / f"{split}_preview.jpg"

    sheet.save(output_path, quality=95)

    print(f"{split.upper()} : {len(samples)} images")
    print(f"Image créée : {output_path}")


# ============================================================
# EXECUTION
# ============================================================

if not DATASET.exists():
    raise FileNotFoundError(DATASET)

print("=" * 55)
print("VISUALISATION DU DATASET AIRCRAFT DAMAGE")
print("=" * 55)

for split in SPLITS:
    generate_contact_sheet(split)

print("\nVisualisations terminées.")
print("Dossier de sortie :", OUTPUT)
