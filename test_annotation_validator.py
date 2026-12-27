
from pathlib import Path

from ml.prefect.vision.annotation_validator import (
    AnnotationValidator,
    print_report,
)

ROOT = Path(__file__).resolve().parent

DATASET = (
    ROOT
    / "data"
    / "processed"
    / "vision"
    / "aircraft_damage_detection_v2"
)

validator = AnnotationValidator(DATASET)
reports = validator.validate_dataset()

for report in reports:
    print_report(report)
