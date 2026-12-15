
from pathlib import Path
from collections import Counter
import csv

REPORT = (
    Path(__file__).parent
    / "aircraft_image_audit"
    / "perceptual_duplicates.csv"
)

pairs = []

with REPORT.open(encoding="utf-8-sig", newline="") as file:
    pairs = list(csv.DictReader(file))

print("=" * 60)
print("RESUME DES SIMILARITES PERCEPTUELLES")
print("=" * 60)

print(f"\nNombre total de paires : {len(pairs)}")

# Répartition par combinaison d'ensembles
combinations = Counter()

for p in pairs:
    splits = sorted([p["split_a"], p["split_b"]])
    combinations[" / ".join(splits)] += 1

print("\n1. REPARTITION PAR ENSEMBLE")

for name, count in sorted(combinations.items()):
    print(f"{name:20} : {count}")

# Distances uniquement entre ensembles différents
print("\n2. SIMILARITES ENTRE ENSEMBLES")

cross = [
    p for p in pairs
    if p["split_a"] != p["split_b"]
]

for threshold in (0, 2, 4, 6, 8, 10):
    count = sum(
        int(p["distance"]) <= threshold
        for p in cross
    )
    print(f"Distance <= {threshold:2} : {count}")

# Paires très similaires
print("\n3. PAIRES INTER-ENSEMBLES LES PLUS SIMILAIRES")

for p in sorted(cross, key=lambda x: int(x["distance"]))[:20]:
    print(
        f"[{p['distance']:>2}] "
        f"{p['split_a']}/{p['image_a']} "
        f"<-> {p['split_b']}/{p['image_b']}"
    )

# Préfixes communs entre ensembles
print("\n4. PREFIXES COMMUNS ENTRE ENSEMBLES")

groups = Counter()

for p in cross:
    a = p["image_a"].split("_")[0]
    b = p["image_b"].split("_")[0]

    if a == b:
        groups[a] += 1

for prefix, count in groups.most_common(20):
    print(f"Prefixe {prefix:10} : {count} paires")

print("\nRésumé terminé.")
