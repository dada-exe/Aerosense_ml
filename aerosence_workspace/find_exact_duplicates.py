
from pathlib import Path
from collections import defaultdict
import hashlib

ROOT = Path(
    r"C:\Users\USER\Desktop\Aerosense_ml"
    r"\data\processed\vision\aircraft_damage_detection"
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

hashes = defaultdict(list)

for split in ("train", "valid", "test"):
    folder = ROOT / split / "images"

    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[digest].append(f"{split}/{path.name}")

print("=" * 55)
print("DOUBLONS EXACTS")
print("=" * 55)

found = False

for digest, files in hashes.items():
    if len(files) > 1:
        found = True
        print("\nSHA256 :", digest)
        for file in files:
            print(" -", file)

if not found:
    print("Aucun doublon exact.")
