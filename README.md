# SkyWatch 🛰️
Real-time Object Detection & Tracking from Drone Imagery

## Overview
_Coming soon_

## Results
### Baseline (COCO-pretrained YOLO11n, no fine-tuning)
Evaluated on the 548 VisDrone val images at 640 px. VisDrone labels were
mapped to 6 matching COCO classes; tricycle classes were excluded.

| Metric | Value |
|---|---|
| mAP50 | 0.152 |
| mAP50-95 | 0.087 |

| Class | AP50 |
|---|---|
| car | 0.422 |
| bus | 0.178 |
| person | 0.165 |
| truck | 0.073 |
| motorcycle | 0.063 |
| bicycle | 0.009 |

## Setup
Requires Python 3.12.

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
_Coming soon_

## Roadmap
- [ ] Setup & Data
- [ ] Training
- [ ] Tracking
- [ ] Optimization
- [ ] Demo & Docs

## License
MIT