"""Evaluate the fine-tuned model on the same 6 classes as the baseline."""
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator

from evaluate_baseline import DST, ROOT, VISDRONE_TO_COCO

MODEL_PATH = ROOT / "runs" / "yolo11n_visdrone" / "weights" / "best.pt"
COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class RemapValidator(DetectionValidator):
    """Convert VisDrone predictions to COCO classes before scoring."""

    def postprocess(self, preds):
        remapped = []
        for pred in super().postprocess(preds):
            new_cls = torch.tensor([VISDRONE_TO_COCO.get(int(c), -1) for c in pred["cls"]],
                                   dtype=pred["cls"].dtype, device=pred["cls"].device)
            keep = new_cls >= 0  # drop tricycles
            pred = {key: value[keep] for key, value in pred.items()}
            pred["cls"] = new_cls[keep]

            # Merged classes can leave two boxes on one object: keep the best one
            best = batched_nms(pred["bboxes"].float(), pred["conf"].float(), pred["cls"], self.args.iou)
            remapped.append({key: value[best] for key, value in pred.items()})
        return remapped


def main():
    model = YOLO(str(MODEL_PATH))
    metrics = model.val(validator=RemapValidator, data=str(DST / "dataset.yaml"),
                        imgsz=640, device="cpu", plots=False, verbose=False,
                        project=str(ROOT / "runs"), name="finetuned")

    print(f"\nmAP50:    {metrics.box.map50:.3f}")
    print(f"mAP50-95: {metrics.box.map:.3f}")
    for i, cls in enumerate(metrics.box.ap_class_index):
        print(f"{COCO_NAMES[int(cls)]:<12} AP50: {metrics.box.ap50[i]:.3f}")


if __name__ == "__main__":
    main()