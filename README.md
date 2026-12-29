# SkyWatch 🛰️
Real-time Object Detection & Tracking from Drone Imagery

## Overview
_Coming soon_

## Results
Both models were evaluated on the 548 VisDrone val images at 640 px, using
the 6 classes shared by VisDrone and COCO (tricycle classes excluded).

| Metric | Pretrained YOLO11n | Fine-tuned (50 epochs) |
|---|---|---|
| mAP50 | 0.152 | **0.369** |
| mAP50-95 | 0.087 | **0.208** |
| Recall | 0.163 | **0.372** |

| Class (AP50) | Pretrained | Fine-tuned |
|---|---|---|
| car | 0.422 | 0.749 |
| bus | 0.178 | 0.427 |
| person | 0.165 | 0.350 |
| motorcycle | 0.063 | 0.326 |
| truck | 0.073 | 0.287 |
| bicycle | 0.009 | 0.077 |

On all 10 VisDrone classes, the fine-tuned model reaches **mAP50 0.314** and
**mAP50-95 0.175** (50 epochs, 1.8 h on a Tesla T4).

![Training curves](docs/training_curves.svg)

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