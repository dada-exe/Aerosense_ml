
from pathlib import Path
from collections import Counter

from ml.prefect.vision.anomaly_detector import (
    AnnotationAnomalyDetector,
)

ROOT = Path(__file__).resolve().parent

DATASET = (
    ROOT
    / "data"
    / "processed"
    / "vision"
    / "aircraft_damage_detection_v2"
)

detector = AnnotationAnomalyDetector(DATASET)

anomalies = detector.analyze_dataset()

output = (
    ROOT
    / "runs"
    / "vision"
    / "anomaly_audit"
    / "annotation_anomalies.csv"
)

detector.export_csv(output)

print("\n========== ANOMALY DETECTION ==========")

print(f"Anomalies détectées : {len(anomalies)}")

print("\nRépartition par type :")

for name, count in Counter(
    anomaly.anomaly_type for anomaly in anomalies
).items():
    print(f"{name:25s}: {count}")

print("\nRépartition par split :")

for name, count in Counter(
    anomaly.split for anomaly in anomalies
).items():
    print(f"{name:10s}: {count}")

print(f"\nRapport CSV : {output}")
