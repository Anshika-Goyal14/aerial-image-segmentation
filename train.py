import torch 
import torch.nn as nn
import random
import torchvision.transforms.functional as TF
import os
import json
import numpy as np
import time

from torch.utils.data import DataLoader
from dataset import LandCoverDataset, make_splits
from model import UNet
from utils import compute_iou, DiceLoss

CLASS_NAMES = ["background", "building", "woodland", "water", "road"]

BATCH_SIZE = 4
EPOCHS = 10
LR = 3e-4
SUBSET = None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(model, loader, optimizer, ce_loss, dice_loss):
    model.train()
    running_loss =0.0
    t0 = time.time()
    for i, (images, masks) in enumerate (loader) :
        images = images.to(device) #(B, 3, 256, 256)
        masks = masks.to(device) #(B, 256, 256)

        optimizer.zero_grad()
        outputs= model(images) #(B, 5, 256, 256)
        loss = ce_loss(outputs, masks) + dice_loss(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if i % 200 == 0:
            
            print(f"  step {i}/{len(loader)}  loss {loss.item():.4f}  t={time.time()-t0:.0f}s")
    return running_loss/ len(loader)


def validate (model, loader, ce_loss, dice_loss):
    model.eval()
    running_loss = 0.0
    all_ious =[]
    with torch.no_grad():
        for images, masks in loader :
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = ce_loss (outputs, masks) + dice_loss (outputs, masks)
            running_loss += loss.item()

            preds = outputs.argmax(dim=1) #per pixel predicted class
            all_ious.append(compute_iou(preds, masks))

    ious = np.array(all_ious)
    per_class_iou = np.nanmean(ious, axis = 0) #average each class over batches 
    mean_iou = np.nanmean(per_class_iou)
    return running_loss/ len(loader), mean_iou, per_class_iou


def main ():
    train_patches, val_patches, _ = make_splits("landcover_ai", "landcover_ai/output")
    if SUBSET:
        train_patches = train_patches[:SUBSET]
        val_patches = val_patches[:max(SUBSET // 4, 8)]
        
    #val_patches = val_patches[:100]
    random.Random(0).shuffle(val_patches)
    val_patches = val_patches[:200]
    
    train_ds = LandCoverDataset(train_patches, "landcover_ai/output", train=True)
    val_ds = LandCoverDataset(val_patches, "landcover_ai/output", train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    print(f"Train patches: {len(train_ds)}, Val patches: {len(val_ds)}")


    model = UNet(in_channels=3, num_classes=5).to(device)
    ce_loss = nn.CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes=5)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5
    )

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    history = {"train_loss": [], "val_loss": [], "val_miou": []}
    best_miou = 0.0

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, ce_loss, dice_loss)
        val_loss, mean_iou, per_class = validate(model, val_loader, ce_loss, dice_loss)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_miou"].append(float(mean_iou))

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {epoch + 1}/{EPOCHS}  (lr {lr_now:.6f})")
        print(f"  Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f} | Val mIoU: {mean_iou:.4f}")
        print("  Per-class IoU: " + ", ".join(
            f"{n}={v:.3f}" for n, v in zip(CLASS_NAMES, per_class)))

       
        if mean_iou > best_miou:
            best_miou = mean_iou
            torch.save(model.state_dict(), "checkpoints/best_unet.pth")
            print(f"  Saved best model (mIoU {mean_iou:.4f})")

        # save history every epoch so an interrupted run doesn't lose it
        with open("outputs/history.json", "w") as f:
            json.dump(history, f)


if __name__ == "__main__":
    main()








