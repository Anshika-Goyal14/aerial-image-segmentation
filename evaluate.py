import os
import sys
import json
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from dataset import LandCoverDataset, make_splits
from model import UNet

CKPT = "checkpoints/best_unet_v2.pth"
OUT_DIR = "results_v2"

CLASS_NAMES = ["background", "building", "woodland", "water", "road"]
NUM_CLASSES = 5
# one RGB colour per class, used to paint masks
COLORS = np.array([
    [60, 60, 60],     # background: dark grey
    [220, 50, 50],    # building:   red
    [40, 160, 60],    # woodland:   green
    [50, 90, 220],    # water:      blue
    [240, 220, 50],   # road:       yellow
], dtype=np.uint8)

LIMIT = None   # None for the real run
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path):
    model = UNet(3, NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model


def confusion_matrix_loader(model, loader):
    # rows = true class, columns = predicted class, counted over every test pixel
    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64)
    with torch.no_grad():
        for i, (images, masks) in enumerate(loader):
            images = images.to(device)
            outputs = model(images)                      # (B, 5, 512, 512)
            preds = outputs.argmax(dim=1).cpu()
            # encode each pixel's (true, pred) pair as one number: true * 5 + pred
            pair = masks.flatten() * NUM_CLASSES + preds.flatten()
            counts = torch.bincount(pair, minlength=NUM_CLASSES ** 2)
            conf += counts.reshape(NUM_CLASSES, NUM_CLASSES)
            if i % 50 == 0:
                print(f"  batch {i}/{len(loader)}")
    return conf


def metrics_from_confusion(conf):
    diag = conf.diag().float()                           # pixels predicted correctly per class
    union = conf.sum(dim=1).float() + conf.sum(dim=0).float() - diag
    iou = diag / union
    pixel_acc = diag.sum() / conf.sum()
    return iou.numpy(), float(np.nanmean(iou.numpy())), float(pixel_acc)


def clean(v):
   
    return None if np.isnan(v) else float(v)


def save_confusion_plot(conf, path):
    cm = conf.float() / conf.sum(dim=1, keepdim=True).clamp(min=1)   
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm.numpy(), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black")
    fig.colorbar(im)
    ax.set_title("Pixel confusion matrix (row-normalised)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_predictions(model, dataset, path, n=6):
    indices = random.Random(0).sample(range(len(dataset)), n)   # fixed seed: same patches every run
    mean = torch.tensor(dataset.mean).view(3, 1, 1)
    std = torch.tensor(dataset.std).view(3, 1, 1)

    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    for row, i in enumerate(indices):
        image, mask = dataset[i]
        with torch.no_grad():
            pred = model(image.unsqueeze(0).to(device)).argmax(dim=1).squeeze(0).cpu().numpy()

        shown = (image * std + mean).permute(1, 2, 0).clamp(0, 1).numpy()
        axes[row, 0].imshow(shown)
        axes[row, 1].imshow(COLORS[mask.numpy()])   # class index -> RGB
        axes[row, 2].imshow(COLORS[pred])
        for ax in axes[row]:
            ax.axis("off")
    axes[0, 0].set_title("Image"); axes[0, 1].set_title("Ground truth"); axes[0, 2].set_title("Prediction")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_history(base_path="results_baseline/history.json",
                 v2_path=f"{OUT_DIR}/history_v2.json",
                 out_path=f"{OUT_DIR}/training_curves.png"):
    with open(base_path) as f:
        base = json.load(f)
    with open(v2_path) as f:
        v2 = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # panel 1: baseline losses
    axes[0].plot(range(1, len(base["train_loss"]) + 1), base["train_loss"], label="train")
    axes[0].plot(range(1, len(base["val_loss"]) + 1), base["val_loss"], label="val")
    axes[0].set_title("Baseline loss (unweighted CE + Dice)")

    # panel 2: v2 losses
    axes[1].plot(range(1, len(v2["train_loss"]) + 1), v2["train_loss"], label="train")
    axes[1].plot(range(1, len(v2["val_loss"]) + 1), v2["val_loss"], label="val")
    axes[1].set_title("v2 loss (class-weighted CE + Dice)")

    # panel 3: validation mIoU, both runs
    axes[2].plot(range(1, len(base["val_miou"]) + 1), base["val_miou"], label="baseline")
    axes[2].plot(range(1, len(v2["val_miou"]) + 1), v2["val_miou"], label="v2")
    axes[2].set_title("Validation mIoU (per-batch approximation)")

    for ax in axes:
        ax.set_xlabel("Epoch within run")
        ax.legend()
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Loss")
    axes[2].set_ylabel("mIoU")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    _, _, test_patches = make_splits("landcover_ai", "landcover_ai/output")
    if LIMIT:
        random.Random(0).shuffle(test_patches)    # shuffle first, or a slice is one scene
        test_patches = test_patches[:LIMIT]

    test_ds = LandCoverDataset(test_patches, "landcover_ai/output", train=False)   # 512x512
    loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=2)
    print(f"Test patches: {len(test_ds)}  |  checkpoint: {CKPT}")

    model = load_model(CKPT)
    conf = confusion_matrix_loader(model, loader)
    iou, miou, pixel_acc = metrics_from_confusion(conf)

    print(f"\nPixel accuracy: {pixel_acc:.4f}")
    print(f"Mean IoU:       {miou:.4f}")
    for name, v in zip(CLASS_NAMES, iou):
        print(f"  {name:<11} IoU = {v:.4f}")

    with open(f"{OUT_DIR}/test_results.json", "w") as f:
        json.dump({"checkpoint": CKPT,
                   "pixel_accuracy": pixel_acc,
                   "mean_iou": miou,
                   "per_class_iou": {n: clean(v) for n, v in zip(CLASS_NAMES, iou)}}, f, indent=2)

    save_confusion_plot(conf, f"{OUT_DIR}/confusion_matrix.png")
    save_predictions(model, test_ds, f"{OUT_DIR}/predictions.png")
    print(f"\nSaved test_results.json, confusion_matrix.png, predictions.png to {OUT_DIR}/")


if __name__ == "__main__":
    if "plots" in sys.argv:
        plot_history()        # only draws the training curves, no model needed
    else:
        main()