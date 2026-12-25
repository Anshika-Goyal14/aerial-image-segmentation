import os
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import LandCoverDataset, make_splits
from model import UNet
from utils import compute_iou, DiceLoss

CLASS_NAMES = ["background", "building", "woodland", "water", "road"]

BATCH_SIZE = 4
EPOCHS = 5      # 2 for the smoke test
LR = 1e-4           # lower than the baseline's 3e-4: we are refining, not starting over
SUBSET = None   # 200 for the smoke test

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(model, loader, optimizer, ce_loss, dice_loss):
    model.train()
    running_loss = 0.0
    t0 = time.time()
    for i, (images, masks) in enumerate(loader):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = ce_loss(outputs, masks) + dice_loss(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if i % 200 == 0:
            print(f"  step {i}/{len(loader)}  loss {loss.item():.4f}  t={time.time()-t0:.0f}s")
    return running_loss / len(loader)


def validate(model, loader, ce_loss, dice_loss):
    model.eval()
    running_loss = 0.0
    all_ious = []
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = ce_loss(outputs, masks) + dice_loss(outputs, masks)
            running_loss += loss.item()

            preds = outputs.argmax(dim=1)
            all_ious.append(compute_iou(preds, masks))

    ious = np.array(all_ious)
    per_class_iou = np.nanmean(ious, axis=0)
    mean_iou = np.nanmean(per_class_iou)
    return running_loss / len(loader), mean_iou, per_class_iou


def main():
    train_patches, val_patches, _ = make_splits("landcover_ai", "landcover_ai/output")
    if SUBSET:
        train_patches = train_patches[:SUBSET]
        val_patches = val_patches[:max(SUBSET // 4, 8)]

    # same fixed 200-patch validation sample as the baseline, so runs are comparable
    random.Random(0).shuffle(val_patches)
    val_patches = val_patches[:200]

    train_ds = LandCoverDataset(train_patches, "landcover_ai/output", train=True)
    val_ds = LandCoverDataset(val_patches, "landcover_ai/output", train=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    print(f"Train patches: {len(train_ds)}, Val patches: {len(val_ds)}")

    # start from the trained baseline
    model = UNet(in_channels=3, num_classes=5).to(device)
    model.load_state_dict(
        torch.load("checkpoints/best_unet.pth", map_location=device, weights_only=True))

    # class weights computed by class_weights.py
    with open("outputs/class_weights.json") as f:
        w = torch.tensor(json.load(f)["weights"], dtype=torch.float32).to(device)
    print("Class weights:", [round(float(x), 3) for x in w])

    ce_loss = nn.CrossEntropyLoss(weight=w)
    dice_loss = DiceLoss(num_classes=5)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    history = {"train_loss": [], "val_loss": [], "val_miou": []}
    best_miou = 0.0

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, ce_loss, dice_loss)
        val_loss, mean_iou, per_class = validate(model, val_loader, ce_loss, dice_loss)
        scheduler.step()    # cosine schedule is stepped once per epoch, no argument

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_miou"].append(float(mean_iou))

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {epoch + 1}/{EPOCHS}  (lr now {lr_now:.6f})")
        print(f"  Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f} | Val mIoU: {mean_iou:.4f}")
        print("  Per-class IoU: " + ", ".join(
            f"{n}={v:.3f}" for n, v in zip(CLASS_NAMES, per_class)))

        if mean_iou > best_miou:
            best_miou = mean_iou
            torch.save(model.state_dict(), "checkpoints/best_unet_v2.pth")
            print(f"  Saved best model (mIoU {mean_iou:.4f})")

        torch.save(model.state_dict(), "checkpoints/last_unet_v2.pth")   # safety net
        with open("outputs/history_v2.json", "w") as f:
            json.dump(history, f)


if __name__ == "__main__":
    main()