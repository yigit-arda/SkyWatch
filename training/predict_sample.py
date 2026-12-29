"""Run a pretrained YOLO model on one image."""
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = ROOT / "data" / "VisDrone" / "images" / "test" / "0000006_01275_d_0000004.jpg"
MODEL_PATH = ROOT / "runs" / "yolo11n_visdrone" / "weights" / "best.pt"


model = YOLO(str(MODEL_PATH))
results = model.predict(str(IMAGE_PATH), conf=0.25, imgsz=1280)
result = results[0]

car_count = 0

for box in result.boxes:
    name = result.names[int(box.cls)]
    print(name,f"{float(box.conf):.2f}")

    if name == "car":
        car_count+=1

print("Cars found:",car_count)

result.show()



