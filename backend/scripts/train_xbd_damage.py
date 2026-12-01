"""
Train and evaluate a Siamese PyTorch building damage classifier on xBD
using pre-disaster and post-disaster satellite image pairs.
Classes: 0=no-damage, 1=minor-damage, 2=major-damage, 3=destroyed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from datasets_info import check_dataset_ready

XBD_DAMAGE_MAP = {
    "no-damage": 0,
    "minor-damage": 1,
    "major-damage": 2,
    "destroyed": 3,
}


class SiameseDamageNet(nn.Module):
    """Siamese CNN comparing pre-disaster and post-disaster building crops."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        feat_dim = 48 * 4 * 4
        self.head = nn.Sequential(
            nn.Linear(feat_dim * 3, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        f_pre = self.encoder(pre)
        f_post = self.encoder(post)
        f_diff = torch.abs(f_post - f_pre)
        return self.head(torch.cat([f_pre, f_post, f_diff], dim=1))


def compute_macro_f1(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = 4) -> float:
    f1s: list[float] = []
    for c in range(num_classes):
        tp = float(((preds == c) & (targets == c)).sum().item())
        fp = float(((preds == c) & (targets != c)).sum().item())
        fn = float(((preds != c) & (targets == c)).sum().item())
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append((2 * tp) / denom)
    return round(float(np.mean(f1s)) if f1s else 0.0, 4)


class XBDDataset(Dataset):
    def __init__(self, split_dir: Path, crop_size: int = 96):
        self.samples: list[tuple[Path, Path, int]] = []
        self.crop_size = crop_size
        labels_dir = split_dir / "labels"
        images_dir = split_dir / "images"
        for lbl_path in sorted(labels_dir.glob("*_post_disaster.json")):
            stem = lbl_path.name.replace("_post_disaster.json", "")
            pre_img = images_dir / f"{stem}_pre_disaster.png"
            post_img = images_dir / f"{stem}_post_disaster.png"
            if not (pre_img.exists() and post_img.exists()):
                continue
            meta = json.loads(lbl_path.read_text())
            feats = meta.get("features", {}).get("xy", [])
            if not feats:
                continue
            subtype = feats[0].get("properties", {}).get("subtype", "no-damage")
            if subtype in XBD_DAMAGE_MAP:
                self.samples.append((pre_img, post_img, XBD_DAMAGE_MAP[subtype]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        pre_p, post_p, label = self.samples[idx]
        pre = Image.open(pre_p).convert("RGB").resize((self.crop_size, self.crop_size))
        post = Image.open(post_p).convert("RGB").resize((self.crop_size, self.crop_size))
        t_pre = torch.from_numpy(np.array(pre, dtype=np.float32) / 255.0).permute(2, 0, 1)
        t_post = torch.from_numpy(np.array(post, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return t_pre, t_post, torch.tensor(label, dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate SiameseDamageNet on xBD")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out-weights", type=Path, default=Path("weights/xbd_siamese.pt"))
    parser.add_argument("--accept-licence", action="store_true")
    args = parser.parse_args()

    status = check_dataset_ready("xbd", args.data_dir, accept_noncommercial=args.accept_licence)
    if not status["ready"]:
        raise SystemExit(f"Dataset check failed: {status['reason']}")

    train_loader = DataLoader(XBDDataset(args.data_dir / "train"), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(XBDDataset(args.data_dir / "hold"), batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SiameseDamageNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for _ in range(args.epochs):
        model.train()
        for pre, post, y in train_loader:
            opt.zero_grad()
            loss = criterion(model(pre.to(device), post.to(device)), y.to(device))
            loss.backward()
            opt.step()

    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for pre, post, y in val_loader:
            logits = model(pre.to(device), post.to(device))
            preds.append(logits.argmax(dim=1).cpu())
            targets.append(y)

    macro_f1 = compute_macro_f1(torch.cat(preds), torch.cat(targets))
    args.out_weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out_weights)
    print(f"Held-out xBD Hold -> Macro F1: {macro_f1}")


if __name__ == "__main__":
    main()
