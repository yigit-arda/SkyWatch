"""Evaluate a COCO-pretrained YOLO model on the VisDrone val set."""
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "VisDrone"
DST = ROOT / "data" / "VisDrone-coco"

# VisDrone class id -> COCO class id (tricycles have no COCO match)
VISDRONE_TO_COCO = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2, 5: 7, 8: 5, 9: 3}


def prepare_labels():
    (DST / "images" / "val").mkdir(parents=True, exist_ok=True)
    (DST / "labels" / "val").mkdir(parents=True, exist_ok=True)

    for image_path in (SRC / "images" / "val").glob("*.jpg"):
        shutil.copy(image_path, DST / "images" / "val" / image_path.name)

        label_name = f"{image_path.stem}.txt"
        new_lines = []
        for line in (SRC / "labels" / "val" / label_name).read_text().splitlines():
            cls, *box = line.split()
            if int(cls) in VISDRONE_TO_COCO:
                new_lines.append(" ".join([str(VISDRONE_TO_COCO[int(cls)]), *box]))
        (DST / "labels" / "val" / label_name).write_text("\n".join(new_lines))


def main():
    model = YOLO("yolo11n.pt")
    prepare_labels()

    config = {"path": str(DST), "train": "images/val", "val": "images/val",
              "names": dict(model.names)}
    config_path = DST / "dataset.yaml"
    config_path.write_text(yaml.safe_dump(config))

    metrics = model.val(data=str(config_path), imgsz=640, device="cpu",
                        project=str(ROOT / "runs"), name="baseline")

    print(f"\nmAP50:    {metrics.box.map50:.3f}")
    print(f"mAP50-95: {metrics.box.map:.3f}")
    for i, cls in enumerate(metrics.box.ap_class_index):
        print(f"{model.names[int(cls)]:<12} AP50: {metrics.box.ap50[i]:.3f}")


if __name__ == "__main__":
    main()