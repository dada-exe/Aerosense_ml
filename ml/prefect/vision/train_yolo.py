# from pathlib import Path
# import torch
# from ultralytics import YOLO

# DATASET = Path(
#     r"C:\Users\hp\Desktop\Aerosense_ML\data\processed\vision\aircraft_damage_detection_v2\data.yaml"
# )

# PROJECT = Path(
#     r"C:\Users\hp\Desktop\Aerosense_ML\runs\vision"
# )



# if not DATASET.is_file():
#     raise FileNotFoundError(f"Dataset introuvable : {DATASET}")

# if not torch.cuda.is_available():
#     raise RuntimeError("CUDA indisponible. Entraînement GPU impossible.")

# print("=" * 55)
# print("AEROSENSE ML - YOLO11N BASELINE")
# print("=" * 55)
# print(f"PyTorch : {torch.__version__}")
# print(f"GPU : {torch.cuda.get_device_name(0)}")
# print(f"Dataset : {DATASET}")
# print("Images : 640 x 640")
# print("Batch : 8")
# print("Epochs : 100")
# print("=" * 55)

# model = YOLO("yolo11n.pt")

# model.train(
#     data=str(DATASET),
#     epochs=100,
#     imgsz=640,
#     batch=8,
#     device=0,
#     workers=0,
#     patience=20,
#     pretrained=True,
#     optimizer="auto",
#     seed=42,
#     deterministic=True,
#     amp=True,
#     cache=False,
#     project=str(PROJECT),
#     name="yolo11n_baseline",
#     exist_ok=False,
#     plots=True,
#     save=True,
#     save_period=10,
#     verbose=True,
# )

# print("\nEntraînement terminé.")

from pathlib import Path
import torch
from ultralytics import YOLO

DATASET = Path(
    r"C:\Users\hp\Desktop\Aerosense_ML\data\processed\vision\aircraft_damage_detection_v2\data.yaml"
)

PROJECT = Path(
    r"C:\Users\hp\Desktop\Aerosense_ML\runs\vision"
)

CHECKPOINT = PROJECT / "yolo11n_baseline-2" / "weights" / "last.pt"

if not DATASET.is_file():
    raise FileNotFoundError(f"Dataset introuvable : {DATASET}")

if not CHECKPOINT.is_file():
    raise FileNotFoundError(f"Checkpoint introuvable : {CHECKPOINT}")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA indisponible. Entraînement GPU impossible.")

print("=" * 55)
print("AEROSENSE ML - RESUME YOLO11N BASELINE")
print("=" * 55)
print(f"PyTorch    : {torch.__version__}")
print(f"GPU        : {torch.cuda.get_device_name(0)}")
print(f"Checkpoint : {CHECKPOINT}")
print("=" * 55)

model = YOLO(str(CHECKPOINT))
model.train(resume=True)

print("\nEntraînement terminé.")
