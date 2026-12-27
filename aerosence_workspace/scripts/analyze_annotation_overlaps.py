
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import csv

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT / "data" / "processed" / "vision"
    / "aircraft_damage_detection_v2"
)

IMAGE_STEM = "02-fiberglass-cracks_jpg.rf.IrteAxsG0dYIP9GHA6cF"

SPLIT = "train"

OUTPUT = (
    ROOT / "runs" / "vision"
    / "overlap_analysis" / IMAGE_STEM
)

THRESHOLDS = [0.10, 0.30, 0.50]


# --------------------------------------------------
# GEOMETRY
# --------------------------------------------------

def calculate_iou(a, b):
    """Calcule l'Intersection over Union de deux boîtes."""

    x_left = max(a["x1"], b["x1"])
    y_top = max(a["y1"], b["y1"])
    x_right = min(a["x2"], b["x2"])
    y_bottom = min(a["y2"], b["y2"])

    intersection_width = max(0, x_right - x_left)
    intersection_height = max(0, y_bottom - y_top)

    intersection = intersection_width * intersection_height

    area_a = (
        (a["x2"] - a["x1"])
        * (a["y2"] - a["y1"])
    )

    area_b = (
        (b["x2"] - b["x1"])
        * (b["y2"] - b["y1"])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_annotations(label_path, image_width, image_height):
    annotations = []

    for index, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        values = line.split()

        if len(values) != 5:
            print(f"Ligne ignorée : {index}")
            continue

        cls = int(float(values[0]))
        xc, yc, w, h = map(float, values[1:])

        annotations.append({
            "id": index,
            "class_id": cls,
            "class_name": "crack" if cls == 0 else "dent",
            "xc": xc,
            "yc": yc,
            "w": w,
            "h": h,
            "x1": (xc - w / 2) * image_width,
            "y1": (yc - h / 2) * image_height,
            "x2": (xc + w / 2) * image_width,
            "y2": (yc + h / 2) * image_height,
        })

    return annotations


# --------------------------------------------------
# PAIRWISE ANALYSIS
# --------------------------------------------------

def analyze_pairs(annotations):
    pairs = []

    for i in range(len(annotations)):
        for j in range(i + 1, len(annotations)):
            a = annotations[i]
            b = annotations[j]

            iou = calculate_iou(a, b)

            if iou >= min(THRESHOLDS):
                pairs.append({
                    "box_a": a["id"],
                    "box_b": b["id"],
                    "class_a": a["class_name"],
                    "class_b": b["class_name"],
                    "iou": round(iou, 4),
                    "same_class": (
                        a["class_id"] == b["class_id"]
                    ),
                })

    return sorted(
        pairs,
        key=lambda item: item["iou"],
        reverse=True,
    )


# --------------------------------------------------
# CONNECTED OVERLAP GROUPS
# --------------------------------------------------

def find_groups(annotations, pairs, threshold):
    parent = {a["id"]: a["id"] for a in annotations}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    for pair in pairs:
        if pair["iou"] >= threshold:
            union(pair["box_a"], pair["box_b"])

    groups = {}

    for annotation in annotations:
        root = find(annotation["id"])
        groups.setdefault(root, []).append(annotation["id"])

    return [
        sorted(group)
        for group in groups.values()
        if len(group) > 1
    ]


# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

def generate_overlay(image, annotations, max_iou):
    output = image.copy()
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default()

    for ann in annotations:
        box_id = ann["id"]
        overlap = max_iou[box_id]

        if overlap >= 0.50:
            color = (255, 0, 0)
        elif overlap >= 0.30:
            color = (255, 150, 0)
        elif overlap >= 0.10:
            color = (255, 220, 0)
        else:
            color = (0, 200, 80)

        coords = (
            ann["x1"], ann["y1"],
            ann["x2"], ann["y2"],
        )

        draw.rectangle(coords, outline=color, width=2)

        label = f'{box_id} (IoU max: {overlap:.2f})'

        text_x = max(0, int(ann["x1"]))
        text_y = max(0, int(ann["y1"]) - 12)

        draw.text(
            (text_x, text_y),
            label,
            fill=color,
            font=font,
            stroke_width=1,
            stroke_fill=(0, 0, 0),
        )

    return output


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    image_path = (
        DATASET / SPLIT / "images"
        / f"{IMAGE_STEM}.jpg"
    )

    label_path = (
        DATASET / SPLIT / "labels"
        / f"{IMAGE_STEM}.txt"
    )

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    annotations = load_annotations(
        label_path, width, height
    )

    pairs = analyze_pairs(annotations)

    max_iou = {
        ann["id"]: 0.0
        for ann in annotations
    }

    for pair in pairs:
        a = pair["box_a"]
        b = pair["box_b"]

        max_iou[a] = max(max_iou[a], pair["iou"])
        max_iou[b] = max(max_iou[b], pair["iou"])

    # CSV des paires
    pair_csv = OUTPUT / "overlapping_pairs.csv"

    with pair_csv.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        fields = [
            "box_a", "box_b", "class_a",
            "class_b", "iou", "same_class",
        ]

        writer = csv.DictWriter(
            file, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(pairs)

    # CSV du résumé par boîte
    summary_csv = OUTPUT / "box_summary.csv"

    with summary_csv.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        fields = [
            "box_id", "class_name", "max_iou",
            "overlap_count", "width_px", "height_px",
        ]

        writer = csv.DictWriter(
            file, fieldnames=fields
        )
        writer.writeheader()

        for ann in annotations:
            count = sum(
                1 for p in pairs
                if ann["id"] in (p["box_a"], p["box_b"])
            )

            writer.writerow({
                "box_id": ann["id"],
                "class_name": ann["class_name"],
                "max_iou": round(max_iou[ann["id"]], 4),
                "overlap_count": count,
                "width_px": round(ann["x2"] - ann["x1"], 2),
                "height_px": round(ann["y2"] - ann["y1"], 2),
            })

    # Image avec couleurs selon le chevauchement maximal
    overlay = generate_overlay(
        image, annotations, max_iou
    )

    overlay.save(OUTPUT / "overlap_map.jpg")

    # Groupes connectés
    print("\nGROUPES DE CHEVAUCHEMENT")

    for threshold in THRESHOLDS:
        groups = find_groups(
            annotations, pairs, threshold
        )

        print(f"\nIoU >= {threshold:.2f}")

        if not groups:
            print("Aucun groupe")
        else:
            for group in groups:
                print("Boîtes :", group)

    # Paires les plus importantes
    print("\nTOP 15 DES CHEVAUCHEMENTS")

    for pair in pairs[:15]:
        print(
            f"Boîtes {pair['box_a']:02d} et "
            f"{pair['box_b']:02d} : "
            f"IoU={pair['iou']:.3f}"
        )

    print("\nRÉSULTATS")
    print("Annotations :", len(annotations))
    print("Paires avec IoU >= 0.10 :", len(pairs))
    print("Dossier :", OUTPUT)


if __name__ == "__main__":
    main()
