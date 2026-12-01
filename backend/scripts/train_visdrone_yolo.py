"""
Fine-tune and evaluate YOLOv8 on VisDrone2019-DET (people & vehicles).
Reports mAP@50, mAP@50-95, precision, recall, and F1 on the held-out val split.
"""

import argparse
from pathlib import Path
from PIL import Image

from datasets_info import check_dataset_ready

VISDRONE_CLASSES = {
    1: 0,  # pedestrian
    2: 1,  # people
    3: 2,  # bicycle
    4: 3,  # car
    5: 4,  # van
    6: 5,  # truck
    7: 6,  # tricycle
    8: 7,  # awning-tricycle
    9: 8,  # bus
    10: 9, # motor
}

CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]


def convert_visdrone_split_to_yolo(split_dir: Path, out_labels_dir: Path) -> int:
    """Convert VisDrone <x,y,w,h,score,category,...> annotations to normalized YOLO txt files."""
    ann_dir = split_dir / "annotations"
    img_dir = split_dir / "images"
    out_labels_dir.mkdir(parents=True, exist_ok=True)
    converted = 0

    for ann_file in sorted(ann_dir.glob("*.txt")):
        img_file = img_dir / f"{ann_file.stem}.jpg"
        if not img_file.exists():
            continue
        with Image.open(img_file) as im:
            w_img, h_img = im.size

        lines_out: list[str] = []
        for line in ann_file.read_text().splitlines():
            parts = [p.strip() for p in line.split(",") if p.strip()]
            if len(parts) < 6:
                continue
            x, y, w, h, _score, cat = map(int, parts[:6])
            if cat not in VISDRONE_CLASSES or w <= 0 or h <= 0:
                continue
            cls_id = VISDRONE_CLASSES[cat]
            cx = (x + w / 2.0) / w_img
            cy = (y + h / 2.0) / h_img
            nw = w / w_img
            nh = h / h_img
            lines_out.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        (out_labels_dir / ann_file.name).write_text("\n".join(lines_out))
        converted += 1
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate YOLOv8 on VisDrone2019-DET")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--base-weights", type=str, default="yolov8n.pt")
    parser.add_argument("--accept-licence", action="store_true")
    args = parser.parse_args()

    status = check_dataset_ready("visdrone", args.data_dir, accept_noncommercial=args.accept_licence)
    if not status["ready"]:
        raise SystemExit(f"Dataset check failed: {status['reason']}")

    train_dir = args.data_dir / "VisDrone2019-DET-train"
    val_dir = args.data_dir / "VisDrone2019-DET-val"
    convert_visdrone_split_to_yolo(train_dir, train_dir / "labels")
    convert_visdrone_split_to_yolo(val_dir, val_dir / "labels")

    yaml_path = args.data_dir / "visdrone.yaml"
    yaml_lines = [
        f"path: {args.data_dir.resolve()}",
        "train: VisDrone2019-DET-train/images",
        "val: VisDrone2019-DET-val/images",
        f"nc: {len(CLASS_NAMES)}",
        f"names: {CLASS_NAMES}",
    ]
    yaml_path.write_text("\n".join(yaml_lines))

    from ultralytics import YOLO

    model = YOLO(args.base_weights)
    model.train(data=str(yaml_path), epochs=args.epochs, imgsz=args.imgsz, project="runs/visdrone", name="yolov8")
    metrics = model.val(data=str(yaml_path), split="val")

    p = float(metrics.box.mp)
    r = float(metrics.box.mr)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    print(f"Held-out VisDrone Val -> mAP@50: {metrics.box.map50:.4f}, mAP@50-95: {metrics.box.map:.4f}, F1: {f1:.4f}")


if __name__ == "__main__":
    main()
