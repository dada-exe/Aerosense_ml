
from pathlib import Path
from collections import Counter
from PIL import Image, ImageOps
import hashlib
import csv

ROOT = Path(
    r"C:\Users\USER\Desktop\Aerosense_ml"
)

DATASET = (
    ROOT / "data" / "processed"
    / "vision" / "aircraft_damage_detection"
)

REPORT = (
    Path(__file__).parent
    / "aircraft_image_audit"
    / "perceptual_duplicates.csv"
)

THRESHOLD = 2


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pixel_hash(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        digest = hashlib.sha256()
        digest.update(str(im.size).encode())
        digest.update(im.tobytes())
        return digest.hexdigest(), im.size


def label_hash(split, filename):
    label = (
        DATASET / split / "labels"
        / (Path(filename).stem + ".txt")
    )

    if not label.exists():
        return "LABEL_MISSING"

    return file_hash(label)


with REPORT.open(encoding="utf-8-sig", newline="") as f:
    pairs = list(csv.DictReader(f))

# Seulement les correspondances inter-ensembles
# de distance <= 2
candidates = [
    p for p in pairs
    if p["split_a"] != p["split_b"]
    and int(p["distance"]) <= THRESHOLD
]

print("=" * 65)
print("VERIFICATION DES DOUBLONS INTER-ENSEMBLES")
print("=" * 65)
print("Paires à examiner :", len(candidates))

cache = {}
results = []

for p in candidates:
    key_a = (p["split_a"], p["image_a"])
    key_b = (p["split_b"], p["image_b"])

    for key in (key_a, key_b):
        if key not in cache:
            path = DATASET / key[0] / "images" / key[1]

            try:
                phash, size = pixel_hash(path)
                cache[key] = {
                    "file_hash": file_hash(path),
                    "pixel_hash": phash,
                    "size": size,
                    "label_hash": label_hash(*key),
                }
            except Exception as e:
                cache[key] = {"error": str(e)}

    a = cache[key_a]
    b = cache[key_b]

    if "error" in a or "error" in b:
        status = "READ_ERROR"
    elif a["file_hash"] == b["file_hash"]:
        status = "BYTE_IDENTICAL"
    elif a["pixel_hash"] == b["pixel_hash"]:
        status = "PIXEL_IDENTICAL"
    else:
        status = "VISUALLY_SIMILAR_ONLY"

    results.append({
        "split_a": key_a[0],
        "image_a": key_a[1],
        "split_b": key_b[0],
        "image_b": key_b[1],
        "phash_distance": p["distance"],
        "status": status,
        "same_labels": (
            a.get("label_hash") == b.get("label_hash")
        ),
        "size_a": a.get("size"),
        "size_b": b.get("size"),
    })

print("\n1. CLASSIFICATION DES PAIRES")

counts = Counter(r["status"] for r in results)

for status, count in counts.most_common():
    print(f"{status:25} : {count}")

print("\n2. PREMIERES CORRESPONDANCES")

for r in results[:30]:
    print(
        f"[{r['phash_distance']}] {r['status']} | "
        f"{r['split_a']}/{r['image_a']} <-> "
        f"{r['split_b']}/{r['image_b']}"
    )

print("\n3. PREFIXES COMMUNS")

prefixes = Counter()

for r in results:
    a = r["image_a"].split("_")[0]
    b = r["image_b"].split("_")[0]

    if a == b:
        prefixes[a] += 1

for prefix, count in prefixes.most_common(20):
    print(f"{prefix:12} : {count}")

output = (
    Path(__file__).parent
    / "aircraft_image_audit"
    / "cross_split_verification.csv"
)

with output.open("w", newline="", encoding="utf-8-sig") as f:
    fields = list(results[0].keys()) if results else []
    writer = csv.DictWriter(f, fieldnames=fields)
    if fields:
        writer.writeheader()
        writer.writerows(results)

print("\nRapport détaillé :", output)
print("Vérification terminée.")
