
from pathlib import Path
from itertools import combinations

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT / "data" / "processed" / "vision"
    / "aircraft_damage_detection_v2"
)

OUTPUT = ROOT / "runs" / "vision" / "image_registration_sift"
OUTPUT.mkdir(parents=True, exist_ok=True)

NAMES = [
    "IMG_2911-6g3_jpg.rf.0bosbgzyKWD5PuCHXeLM",
    "IMG_2911-6g3_jpg.rf.IN7I46D7dJ10F9I4A6jq",
    "IMG_2911-6g3_jpg.rf.kbe3EfL11UG11Jcauu0f",
]

RATIO_TEST = 0.75
RANSAC_THRESHOLD = 4.0


def find_image(stem):
    matches = list(DATASET.rglob(stem + ".jpg"))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"{stem}: {len(matches)} images trouvées"
        )

    return matches[0]


def load_image_and_boxes(stem):
    image_path = find_image(stem)
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Image illisible : {image_path}")

    split_dir = image_path.parent.parent
    label_path = split_dir / "labels" / f"{stem}.txt"

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    height, width = image.shape[:2]
    boxes = []

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()

        if len(parts) != 5:
            continue

        cls, xc, yc, bw, bh = map(float, parts)

        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height

        boxes.append({
            "class": int(cls),
            "polygon": np.array([
                [x1, y1],
                [x2, y1],
                [x2, y2],
                [x1, y2],
            ], dtype=np.float32),
        })

    return image, boxes, image_path


def detect_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Amélioration modérée du contraste local.
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )
    gray = clahe.apply(gray)

    sift = cv2.SIFT_create(
        nfeatures=5000,
        contrastThreshold=0.02,
        edgeThreshold=10,
        sigma=1.6,
    )

    keypoints, descriptors = sift.detectAndCompute(gray, None)

    return keypoints, descriptors


def mutual_matches(desc_a, desc_b):
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    forward = matcher.knnMatch(desc_a, desc_b, k=2)
    backward = matcher.knnMatch(desc_b, desc_a, k=2)

    good_forward = {}

    for pair in forward:
        if len(pair) < 2:
            continue

        first, second = pair

        if first.distance < RATIO_TEST * second.distance:
            good_forward[first.queryIdx] = first

    good_backward = {}

    for pair in backward:
        if len(pair) < 2:
            continue

        first, second = pair

        if first.distance < RATIO_TEST * second.distance:
            good_backward[first.queryIdx] = first.trainIdx

    mutual = []

    for idx_a, match in good_forward.items():
        idx_b = match.trainIdx

        if good_backward.get(idx_b) == idx_a:
            mutual.append(match)

    return mutual


def polygon_iou(poly_a, poly_b):
    area_a = abs(cv2.contourArea(poly_a.astype(np.float32)))
    area_b = abs(cv2.contourArea(poly_b.astype(np.float32)))

    if area_a <= 0 or area_b <= 0:
        return 0.0

    try:
        intersection, _ = cv2.intersectConvexConvex(
            poly_a.astype(np.float32),
            poly_b.astype(np.float32),
        )
    except cv2.error:
        return 0.0

    union = area_a + area_b - intersection

    return float(intersection / union) if union > 0 else 0.0


def compare_boxes(boxes_a, boxes_b, homography):
    for class_id in (0, 1):
        class_a = [b for b in boxes_a if b["class"] == class_id]
        class_b = [b for b in boxes_b if b["class"] == class_id]

        label = "CRACK" if class_id == 0 else "DENT"

        print(f"\n{label}")
        print(f"Boîtes A : {len(class_a)}")
        print(f"Boîtes B : {len(class_b)}")

        pairs = []

        for index_a, box_a in enumerate(class_a):
            transformed = cv2.perspectiveTransform(
                box_a["polygon"].reshape(-1, 1, 2),
                homography,
            ).reshape(-1, 2)

            for index_b, box_b in enumerate(class_b):
                score = polygon_iou(
                    transformed,
                    box_b["polygon"],
                )

                pairs.append((score, index_a + 1, index_b + 1))

        pairs.sort(reverse=True)

        if not pairs:
            print("Aucune paire à comparer.")
            continue

        for score, idx_a, idx_b in pairs[:10]:
            print(
                f"A#{idx_a:02d} <-> B#{idx_b:02d}"
                f" | IoU recalé = {score:.3f}"
            )

        print(
            "Paires IoU >= 0.50 :",
            sum(s >= 0.50 for s, _, _ in pairs),
        )
        print(
            "Paires IoU >= 0.25 :",
            sum(s >= 0.25 for s, _, _ in pairs),
        )


def compare_pair(name_a, name_b, data):
    image_a, boxes_a, _ = data[name_a]
    image_b, boxes_b, _ = data[name_b]

    print("\n" + "=" * 75)
    print(f"{name_a.split('.rf.')[-1]} VS {name_b.split('.rf.')[-1]}")
    print("=" * 75)

    kp_a, desc_a = detect_features(image_a)
    kp_b, desc_b = detect_features(image_b)

    print(f"Points SIFT image A : {len(kp_a)}")
    print(f"Points SIFT image B : {len(kp_b)}")

    if desc_a is None or desc_b is None:
        print("Descripteurs insuffisants.")
        return

    matches = mutual_matches(desc_a, desc_b)

    print(f"Correspondances mutuelles : {len(matches)}")

    if len(matches) < 8:
        print("Pas assez de correspondances pour estimer une homographie.")
        return

    points_a = np.float32(
        [kp_a[m.queryIdx].pt for m in matches]
    ).reshape(-1, 1, 2)

    points_b = np.float32(
        [kp_b[m.trainIdx].pt for m in matches]
    ).reshape(-1, 1, 2)

    homography, mask = cv2.findHomography(
        points_a,
        points_b,
        cv2.RANSAC,
        RANSAC_THRESHOLD,
    )

    if homography is None or mask is None:
        print("Échec de l'homographie.")
        return

    inliers = mask.ravel().astype(bool)
    inlier_count = int(inliers.sum())
    ratio = inlier_count / len(matches)

    projected = cv2.perspectiveTransform(points_a, homography)

    errors = np.linalg.norm(
        projected.reshape(-1, 2) - points_b.reshape(-1, 2),
        axis=1,
    )

    median_error = float(np.median(errors[inliers]))

    # Couverture spatiale des points retenus.
    h, w = image_a.shape[:2]
    inlier_points = points_a.reshape(-1, 2)[inliers]

    x_range = np.ptp(inlier_points[:, 0]) if inlier_count else 0
    y_range = np.ptp(inlier_points[:, 1]) if inlier_count else 0

    coverage = (x_range * y_range) / (w * h)

    corners = np.float32([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1],
    ]).reshape(-1, 1, 2)

    transformed_corners = cv2.perspectiveTransform(
        corners, homography
    )

    surface_ratio = (
        abs(cv2.contourArea(transformed_corners))
        / (w * h)
    )

    print(f"Correspondances cohérentes : {inlier_count}")
    print(f"Ratio d'inliers : {ratio:.2%}")
    print(f"Erreur médiane : {median_error:.2f} pixels")
    print(f"Couverture spatiale : {coverage:.2%}")
    print(f"Ratio de surface transformée : {surface_ratio:.3f}")

    print("\nHomographie :")
    print(homography)

    print("\nComparaison des annotations :")
    compare_boxes(boxes_a, boxes_b, homography)

    # Afficher uniquement les correspondances validées par RANSAC.
    visualization = cv2.drawMatches(
        image_a,
        kp_a,
        image_b,
        kp_b,
        matches,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(0, 0, 255),
        matchesMask=mask.ravel().tolist(),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    output_name = (
        f"{name_a.split('.rf.')[-1]}_VS_"
        f"{name_b.split('.rf.')[-1]}.jpg"
    )

    output_path = OUTPUT / output_name
    cv2.imwrite(str(output_path), visualization)

    print(f"\nVisualisation : {output_path}")


def main():
    if not hasattr(cv2, "SIFT_create"):
        raise RuntimeError(
            "SIFT indisponible dans cette installation OpenCV."
        )

    data = {}

    for name in NAMES:
        image, boxes, path = load_image_and_boxes(name)
        data[name] = (image, boxes, path)

        print(f"\nImage : {path.name}")
        print(f"Dimensions : {image.shape[1]} x {image.shape[0]}")
        print(f"Annotations : {len(boxes)}")

    for name_a, name_b in combinations(NAMES, 2):
        compare_pair(name_a, name_b, data)


if __name__ == "__main__":
    main()
