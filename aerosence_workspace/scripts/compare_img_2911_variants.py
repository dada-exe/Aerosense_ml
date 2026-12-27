
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT
    / "data"
    / "processed"
    / "vision"
    / "aircraft_damage_detection_v2"
)

NAMES = [
    "IMG_2911-6g3_jpg.rf.0bosbgzyKWD5PuCHXeLM.jpg",
    "IMG_2911-6g3_jpg.rf.IN7I46D7dJ10F9I4A6jq.jpg",
    "IMG_2911-6g3_jpg.rf.kbe3EfL11UG11Jcauu0f.jpg",
]

OUTPUT_DIR = ROOT / "runs" / "vision" / "annotation_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_IMAGE = OUTPUT_DIR / "img_2911_annotated_comparison.jpg"

CLASS_NAMES = {
    0: "crack",
    1: "dent",
}

CLASS_COLORS = {
    0: (255, 0, 0),    # Rouge
    1: (0, 100, 255),  # Bleu
}


# ============================================================
# RECHERCHE DES IMAGES
# ============================================================

def find_image(name):
    matches = list(DATASET.rglob(name))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Image {name} : {len(matches)} occurrence(s) trouvée(s)."
        )

    return matches[0]


# ============================================================
# CHARGEMENT DES ANNOTATIONS YOLO
# ============================================================

def load_annotations(image_path):
    split_dir = image_path.parent.parent

    label_path = (
        split_dir
        / "labels"
        / f"{image_path.stem}.txt"
    )

    if not label_path.exists():
        raise FileNotFoundError(
            f"Annotation introuvable : {label_path}"
        )

    annotations = []

    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        parts = line.split()

        if not parts:
            continue

        if len(parts) != 5:
            raise ValueError(
                f"Format YOLO invalide : {label_path}, "
                f"ligne {line_number}"
            )

        cls, xc, yc, bw, bh = map(float, parts)

        if cls not in CLASS_NAMES:
            raise ValueError(
                f"Classe inconnue {cls} dans {label_path}"
            )

        annotations.append((int(cls), xc, yc, bw, bh))

    return annotations, label_path


# ============================================================
# DESSIN DES BOUNDING BOXES
# ============================================================

def draw_yolo_annotations(image, annotations):
    image = image.copy()
    draw = ImageDraw.Draw(image)

    width, height = image.size

    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()

    for cls, xc, yc, bw, bh in annotations:

        # Conversion coordonnées YOLO -> pixels
        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height

        color = CLASS_COLORS[cls]
        label = CLASS_NAMES[cls]

        # Rectangle
        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=2,
        )

        # Fond du texte
        text_bbox = draw.textbbox(
            (x1, max(0, y1 - 16)),
            label,
            font=font,
        )

        draw.rectangle(
            text_bbox,
            fill=color,
        )

        # Nom de classe
        draw.text(
            (x1, max(0, y1 - 16)),
            label,
            fill=(255, 255, 255),
            font=font,
        )

    return image


# ============================================================
# COMPARAISON PHASH ET SSIM
# ============================================================

def compare_images(images):
    names = list(images.keys())

    print("\n" + "=" * 65)
    print("COMPARAISON PERCEPTUELLE")
    print("=" * 65)

    for i in range(len(names)):
        for j in range(i + 1, len(names)):

            name_a = names[i]
            name_b = names[j]

            img_a = images[name_a]
            img_b = images[name_b]

            hash_a = imagehash.phash(img_a)
            hash_b = imagehash.phash(img_b)

            distance = hash_a - hash_b

            a = np.asarray(
                img_a.resize((256, 256))
            )

            b = np.asarray(
                img_b.resize((256, 256))
            )

            ssim = structural_similarity(
                a,
                b,
                channel_axis=2,
                data_range=255,
            )

            print(f"\nA : {name_a}")
            print(f"B : {name_b}")
            print(f"Distance pHash : {distance}")
            print(f"SSIM : {ssim:.4f}")


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    images = {}
    image_paths = {}
    annotations_by_image = {}

    print("=" * 65)
    print("INSPECTION DES VARIANTES IMG_2911-6g3")
    print("=" * 65)

    # Chargement des images et annotations
    for name in NAMES:

        image_path = find_image(name)
        image = Image.open(image_path).convert("RGB")

        annotations, label_path = load_annotations(image_path)

        images[name] = image
        image_paths[name] = image_path
        annotations_by_image[name] = annotations

        crack_count = sum(
            1 for ann in annotations if ann[0] == 0
        )

        dent_count = sum(
            1 for ann in annotations if ann[0] == 1
        )

        print(f"\nImage : {name}")
        print(f"Split : {image_path.parent.parent.name}")
        print(f"Dimensions : {image.size}")
        print(f"Label : {label_path}")
        print(f"Annotations : {len(annotations)}")
        print(f"Cracks : {crack_count}")
        print(f"Dents : {dent_count}")

    print(f"\nImages chargées : {len(images)}/3")

    # Comparaison perceptuelle
    compare_images(images)

    # ========================================================
    # CRÉATION DE LA COMPARAISON VISUELLE ANNOTÉE
    # ========================================================

    image_width = 416
    image_height = 416
    panel_width = 450
    header_height = 55
    footer_height = 35

    canvas = Image.new(
        "RGB",
        (
            len(NAMES) * panel_width,
            header_height + image_height + footer_height,
        ),
        (245, 245, 245),
    )

    draw = ImageDraw.Draw(canvas)

    try:
        font = ImageFont.truetype("arial.ttf", 13)
        title_font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
        title_font = font

    for index, name in enumerate(NAMES):

        image = images[name]
        annotations = annotations_by_image[name]

        annotated_image = draw_yolo_annotations(
            image,
            annotations,
        )

        x = index * panel_width

        # Titre
        draw.text(
            (x + 5, 5),
            name[:38],
            fill=(0, 0, 0),
            font=title_font,
        )

        # Image annotée
        canvas.paste(
            annotated_image,
            (x + 10, header_height),
        )

        # Compteurs
        crack_count = sum(
            1 for ann in annotations if ann[0] == 0
        )

        dent_count = sum(
            1 for ann in annotations if ann[0] == 1
        )

        footer = (
            f"Cracks: {crack_count} | Dents: {dent_count}"
        )

        draw.text(
            (x + 10, header_height + image_height + 8),
            footer,
            fill=(0, 0, 0),
            font=font,
        )

    canvas.save(
        OUTPUT_IMAGE,
        quality=95,
    )

    print("\n" + "=" * 65)
    print("COMPARAISON VISUELLE TERMINÉE")
    print("=" * 65)

    print(f"\nImage exportée : {OUTPUT_IMAGE}")
    print("\nLégende :")
    print("  Rouge : crack")
    print("  Bleu  : dent")


if __name__ == "__main__":
    main()
