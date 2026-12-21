"""Draw ground-truth boxes on random VisDrone training images."""
import random
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "data" / "VisDrone" / "images" / "train"
LABEL_DIR = ROOT / "data" / "VisDrone" / "labels" / "train"
OUT_DIR = ROOT / "docs" / "samples"

NUM_IMAGES = 6
SEED = 42

CLASS_NAMES = ["pedestrian", "people", "bicycle", "car", "van",
               "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def draw_labels(image_path, label_path):
    img = cv2.imread(str(image_path))
    h, w = img.shape[:2]

    for line in label_path.read_text().splitlines():
        parts = line.split()
        cls = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])

        # Normalized center/size -> pixel corners
        x1 = round((xc - bw / 2) * w)
        y1 = round((yc - bh / 2) * h)
        x2 = round((xc + bw / 2) * w)
        y2 = round((yc + bh / 2) * h)

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, CLASS_NAMES[cls], (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return img


def main():
    images = sorted(IMAGE_DIR.glob("*.jpg"))
    print(f"Found {len(images)} training images")

    random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for image_path in random.sample(images, NUM_IMAGES):
        label_path = LABEL_DIR / f"{image_path.stem}.txt"
        img = draw_labels(image_path, label_path)
        out_path = OUT_DIR / image_path.name
        cv2.imwrite(str(out_path), img)
        print("Saved", out_path)


if __name__ == "__main__":
    main()