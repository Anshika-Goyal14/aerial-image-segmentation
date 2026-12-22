import os
import json
import random
import numpy as np
import torch 
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from dataset import LandCoverDataset, make_splits
from model import UNet

CLASS_NAMES = ["background", "building", "woodland", "water", "road"]
NUM_CLASSES = 5
# one RGB colour per class used to paint masks 
COLORS = np.array([
    [60, 60, 60],     # background: dark grey
    [220, 50, 50],    # building:   red
    [40, 160, 60],    # woodland:   green
    [50, 90, 220],    # water:      blue
    [240, 220, 50],   # road:       yellow
], dtype=np.uint8)

LIMIT = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path = "checkpoints/best_unet.pth"):
    model = UNet(3,NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only= True))
    model.eval()
    return model

def confusion_matrix_loader(model, loader):
    #Rows = true class, columns = predicted class, counted over EVERY test pixel

    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype = torch.int64)
    with torch.no_grad():
        for images, masks in loader :
            images = images.to(device)
            outputs = model(images) # (B, 5, 512, 512)

            preds = outputs.argmax(dim =1).cpu()
             # encode each pixel's pair as one number: true * 5 + pred
            pair = masks.flatten() *NUM_CLASSES + preds.flatten()
            counts = torch.bincount(pair, minlength = NUM_CLASSES ** 2)
            conf += counts.reshape(NUM_CLASSES, NUM_CLASSES)

    return conf

def metrics_from_confusion(conf):
    diag = conf.diag().float()
    union = conf.sum(dim=1).float() + conf.sum(dim=0).float() - diag #pixels predicted correctly per class
    iou = diag / union
    pixel_acc = diag.sum() / conf.sum()
    return iou.numpy(), float(np.nanmean(iou.numpy())), float(pixel_acc)

def save_confusion_plot(conf, path="outputs/confusion_matrix.png"):
    cm = conf.float()/ conf.sum(dim =1, keepdim = True)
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

def save_predictions(model, dataset, n=6, path="outputs/predictions.png"):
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
        axes[row, 1].imshow(COLORS[mask.numpy()])  # for colour - class index : RGB
        axes[row, 2].imshow(COLORS[pred])
        for ax in axes[row]:
            ax.axis("off")
    axes[0, 0].set_title("Image"); axes[0, 1].set_title("Ground truth"); axes[0, 2].set_title("Prediction")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def main():
    os.makedirs("outputs", exist_ok=True)
    _, _, test_patches = make_splits("landcover_ai", "landcover_ai/output")
    if LIMIT:
        test_patches = test_patches[:LIMIT]

    test_ds = LandCoverDataset(test_patches, "landcover_ai/output", train=False)   #  512x512 , no randomness
    loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=2)
    print(f"Test patches: {len(test_ds)}")

    model = load_model()
    conf = confusion_matrix_loader(model, loader)
    iou, miou, pixel_acc = metrics_from_confusion(conf)

    print(f"\nPixel accuracy: {pixel_acc:.4f}")
    print(f"Mean IoU:       {miou:.4f}")
    for name, v in zip(CLASS_NAMES, iou):
        print(f"  {name:<11} IoU = {v:.4f}")

    with open("outputs/test_results.json", "w") as f:
        json.dump({"pixel_accuracy": pixel_acc, "mean_iou": miou,
                   "per_class_iou": dict(zip(CLASS_NAMES, [float(v) for v in iou]))}, f, indent=2)

    save_confusion_plot(conf)
    save_predictions(model, test_ds)
    print("\nSaved outputs/test_results.json, confusion_matrix.png, predictions.png")


if __name__ == "__main__":
    main()
