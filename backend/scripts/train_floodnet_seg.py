"""
Train and evaluate a PyTorch semantic segmentation model on FloodNet
(buildings, roads, and flooded vs. non-flooded areas).
Reports mean IoU and macro F1 on the held-out validation split.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from datasets_info import check_dataset_ready

FLOODNET_CLASSES = [
    "background",
    "building_flooded",
    "building_non_flooded",
    "road_flooded",
    "road_non_flooded",
    "water",
    "tree",
    "vehicle",
    "pool",
    "grass",
]


class CompactUNet(nn.Module):
    """Lightweight encoder-decoder segmentation network for UAV FloodNet imagery."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
        self.pool = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU())
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = nn.Sequential(nn.Conv2d(96, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, num_classes, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        up = self.up(x2)
        return self.dec1(torch.cat([up, x1], dim=1))


def compute_iou_and_f1(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> dict[str, float]:
    """Compute macro IoU and macro F1 across present classes on held-out predictions."""
    ious: list[float] = []
    f1s: list[float] = []
    for c in range(num_classes):
        p_c = preds == c
        t_c = targets == c
        tp = float((p_c & t_c).sum().item())
        fp = float((p_c & ~t_c).sum().item())
        fn = float((~p_c & t_c).sum().item())
        denom_iou = tp + fp + fn
        denom_f1 = 2 * tp + fp + fn
        if denom_iou > 0:
            ious.append(tp / denom_iou)
        if denom_f1 > 0:
            f1s.append((2 * tp) / denom_f1)
    return {
        "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
    }


class FloodNetDataset(Dataset):
    def __init__(self, split_dir: Path, img_size: int = 256):
        self.images = sorted((split_dir / f"{split_dir.name}-org-img").glob("*.jpg"))
        self.mask_dir = split_dir / f"{split_dir.name}-label-img"
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img_path = self.images[idx]
        mask_path = self.mask_dir / f"{img_path.stem}_lab.png"
        img = Image.open(img_path).convert("RGB").resize((self.img_size, self.img_size))
        mask = Image.open(mask_path).resize((self.img_size, self.img_size), resample=Image.NEAREST)
        x = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        y = torch.from_numpy(np.array(mask, dtype=np.int64)).clamp(0, len(FLOODNET_CLASSES) - 1)
        return x, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate CompactUNet on FloodNet")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out-weights", type=Path, default=Path("weights/floodnet_unet.pt"))
    parser.add_argument("--accept-licence", action="store_true")
    args = parser.parse_args()

    status = check_dataset_ready("floodnet", args.data_dir, accept_noncommercial=args.accept_licence)
    if not status["ready"]:
        raise SystemExit(f"Dataset check failed: {status['reason']}")

    train_loader = DataLoader(FloodNetDataset(args.data_dir / "train"), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(FloodNetDataset(args.data_dir / "val"), batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CompactUNet(num_classes=len(FLOODNET_CLASSES)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()

    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for x, y in val_loader:
            logits = model(x.to(device))
            all_preds.append(logits.argmax(dim=1).cpu())
            all_targets.append(y)

    metrics = compute_iou_and_f1(torch.cat(all_preds), torch.cat(all_targets), len(FLOODNET_CLASSES))
    args.out_weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out_weights)
    print(f"Held-out FloodNet Val -> Mean IoU: {metrics['mean_iou']}, Macro F1: {metrics['macro_f1']}")


if __name__ == "__main__":
    main()
