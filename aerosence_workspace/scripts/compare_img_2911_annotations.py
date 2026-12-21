
from pathlib import Path
from itertools import combinations

ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT / "data" / "processed" / "vision"
    / "aircraft_damage_detection_v2"
)

NAMES = [
    "IMG_2911-6g3_jpg.rf.0bosbgzyKWD5PuCHXeLM",
    "IMG_2911-6g3_jpg.rf.IN7I46D7dJ10F9I4A6jq",
    "IMG_2911-6g3_jpg.rf.kbe3EfL11UG11Jcauu0f",
]


def load_boxes(stem):
    matches = list(DATASET.rglob(stem + ".txt"))

    # Ne conserver que les fichiers de labels
    matches = [
        path for path in matches
        if path.parent.name == "labels"
    ]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"{stem}: {len(matches)} fichiers labels trouvés"
        )

    boxes = []

    for line in matches[0].read_text(encoding="utf-8").splitlines():
        parts = line.split()

        if len(parts) != 5:
            continue

        cls, xc, yc, w, h = map(float, parts)

        x1 = xc - w / 2
        y1 = yc - h / 2
        x2 = xc + w / 2
        y2 = yc + h / 2

        boxes.append({
            "class": int(cls),
            "xyxy": (x1, y1, x2, y2),
        })

    return boxes, matches[0]


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)

    intersection = iw * ih

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


def compare(a, b):
    results = []

    for cls in (0, 1):
        boxes_a = [x for x in a if x["class"] == cls]
        boxes_b = [x for x in b if x["class"] == cls]

        pairs = []

        for i, box_a in enumerate(boxes_a):
            for j, box_b in enumerate(boxes_b):
                score = iou(box_a["xyxy"], box_b["xyxy"])

                pairs.append((score, i + 1, j + 1))

        pairs.sort(reverse=True)

        results.append((cls, boxes_a, boxes_b, pairs))

    return results


def main():
    loaded = {}

    for name in NAMES:
        boxes, path = load_boxes(name)
        loaded[name] = boxes

        print(f"\n{name}")
        print(f"Label : {path}")
        print(f"Cracks : {sum(b['class'] == 0 for b in boxes)}")
        print(f"Dents  : {sum(b['class'] == 1 for b in boxes)}")

    print("\n" + "=" * 75)
    print("COMPARAISON DES BOUNDING BOXES")
    print("=" * 75)

    for name_a, name_b in combinations(NAMES, 2):
        print(f"\n{ name_a.split('.rf.')[-1] }")
        print(f"VS { name_b.split('.rf.')[-1] }")

        results = compare(
            loaded[name_a],
            loaded[name_b],
        )

        for cls, boxes_a, boxes_b, pairs in results:
            label = "CRACK" if cls == 0 else "DENT"

            print(f"\nClasse : {label}")
            print(f"Boîtes A : {len(boxes_a)}")
            print(f"Boîtes B : {len(boxes_b)}")

            if not pairs:
                print("Aucune paire à comparer.")
                continue

            print("Meilleures correspondances :")

            for score, i, j in pairs[:10]:
                print(
                    f"  A#{i:02d} <-> B#{j:02d}"
                    f" | IoU = {score:.4f}"
                )

            strong = sum(score >= 0.50 for score, _, _ in pairs)
            moderate = sum(score >= 0.25 for score, _, _ in pairs)

            print(f"Paires IoU >= 0.50 : {strong}")
            print(f"Paires IoU >= 0.25 : {moderate}")


if __name__ == "__main__":
    main()
