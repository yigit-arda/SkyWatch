"""Download VisDrone-DET and convert it to YOLO format using Ultralytics."""
from pathlib import Path

from ultralytics import settings
from ultralytics.data.utils import check_det_dataset    

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

def main():
    # Make Ultralytics store datasets inside the project's data/ folder
    settings.update({"datasets_dir": str(DATA_DIR)})

    # Downloads VisDrone (if missing) and converts labels to YOLO format
    info = check_det_dataset("VisDrone.yaml",autodownload=True)

    print("Dataset ready set:", info["path"])
    print("Classes:", info["names"])


if __name__ == "__main__":
    main()