
from pathlib import Path
from collections import defaultdict
import csv
import random

INPUT = Path("aircraft_image_audit/grouped_split_manifest.csv")
OUTPUT = Path("aircraft_image_audit/optimized_grouped_split_manifest.csv")

RATIOS = {
    "train": 0.70,
    "valid": 0.15,
    "test": 0.15,
}

TRIALS = 100_000
SEED = 42

# ------------------------------------------------------------
# CHARGEMENT
# ------------------------------------------------------------

with INPUT.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

groups = defaultdict(list)

for row in rows:
    groups[row["group_id"]].append(row)

group_names = list(groups)

# ------------------------------------------------------------
# STATISTIQUES PAR GROUPE
# ------------------------------------------------------------

stats = {}

for name, members in groups.items():
    stats[name] = {
        "images": len(members),
        "cracks": sum(int(x["crack_count"]) for x in members),
        "dents": sum(int(x["dent_count"]) for x in members),
    }

totals = {
    key: sum(x[key] for x in stats.values())
    for key in ("images", "cracks", "dents")
}

# ------------------------------------------------------------
# FONCTION DE SCORE
# ------------------------------------------------------------

def calculate_score(assignment):
    actual = {
        split: {"images": 0, "cracks": 0, "dents": 0}
        for split in RATIOS
    }

    for group, split in assignment.items():
        for metric in ("images", "cracks", "dents"):
            actual[split][metric] += stats[group][metric]

    score = 0.0

    for split, ratio in RATIOS.items():
        for metric in ("images", "cracks", "dents"):
            target = totals[metric] * ratio
            difference = actual[split][metric] - target

            score += (difference / target) ** 2

    return score, actual


# ------------------------------------------------------------
# RECHERCHE ALEATOIRE
# ------------------------------------------------------------

rng = random.Random(SEED)

best_assignment = None
best_score = float("inf")
best_actual = None

# Mélanger les groupes à chaque essai.
for trial in range(TRIALS):

    shuffled = group_names.copy()
    rng.shuffle(shuffled)

    assignment = {}

    for group in shuffled:
        value = rng.random()

        if value < 0.70:
            split = "train"
        elif value < 0.85:
            split = "valid"
        else:
            split = "test"

        assignment[group] = split

    # Aucun ensemble ne doit être vide.
    if set(assignment.values()) != set(RATIOS):
        continue

    score, actual = calculate_score(assignment)

    if score < best_score:
        best_score = score
        best_assignment = assignment
        best_actual = actual


# ------------------------------------------------------------
# EXPORT DU NOUVEAU MANIFESTE
# ------------------------------------------------------------

if best_assignment is None:
    raise RuntimeError("Aucune répartition valide trouvée.")

for row in rows:
    row["new_split"] = best_assignment[row["group_id"]]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


# ------------------------------------------------------------
# RAPPORT FINAL
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("OPTIMISATION DE LA REPARTITION")
print("=" * 60)

print(f"Groupes : {len(groups)}")
print(f"Essais : {TRIALS}")
print(f"Score : {best_score:.6f}")

for split, ratio in RATIOS.items():
    values = best_actual[split]

    print(f"\n{split.upper()} - objectif {ratio * 100:.0f} %")

    for metric in ("images", "cracks", "dents"):
        target = totals[metric] * ratio
        value = values[metric]

        print(
            f"{metric:10s}: {value:5d} "
            f"(objectif : {target:.1f})"
        )

# Vérification des groupes
group_splits = defaultdict(set)

for row in rows:
    group_splits[row["group_id"]].add(row["new_split"])

leaks = [
    group for group, splits in group_splits.items()
    if len(splits) > 1
]

print("\nFuites entre ensembles :", len(leaks))
print("Manifest :", OUTPUT.resolve())
