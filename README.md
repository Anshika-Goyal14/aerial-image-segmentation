# Aerial Image Segmentation: U-Net from Scratch

A **U-Net written from scratch in PyTorch** that labels every
pixel of an aerial image as one of 5 land-cover classes. Trained and evaluated on the
[LandCover.ai](https://landcover.ai.linuxpolska.com/) dataset.

This is Part 2 of a satellite-imagery series. Part 1 classified whole images
([Satellite Land Use Classifier](https://github.com/Anshika-Goyal14/Satellite-Land-Use-Image-Classifier-)).
This project moves to pixel-level prediction.

---

## Results (full test set, 1,602 patches)

Two models are compared. **Baseline** is the first training run. **v2** continues from the
baseline checkpoint with a class-weighted loss and a cosine learning-rate schedule (see
[Training](#training)). Metrics are computed exactly, by accumulating a pixel confusion
matrix over every test pixel.

| | Baseline | v2 | Change |
|---|---|---|---|
| **Mean IoU** | 0.519 | **0.556** | +0.037 |
| Pixel accuracy | 0.864 | 0.878 | +0.014 |
| IoU: background | 0.801 | 0.824 | +0.023 |
| IoU: building | 0.241 | 0.308 | +0.067 |
| IoU: woodland | 0.815 | 0.829 | +0.014 |
| IoU: water | 0.492 | 0.542 | +0.050 |
| IoU: road | 0.245 | 0.277 | +0.032 |

**How to read this :** v2 is not a controlled test of class weighting. It changed
three things at once: 5 extra epochs, class-weighted loss, cosine decay, and the baseline was
still improving when it stopped. The table shows that this combination helped. It does not show
how much each part contributed. Each model is a single training run, so I can't say how much
the numbers would move with a different seed.

---

## Dataset

[LandCover.ai](https://landcover.ai.linuxpolska.com/): 41 large aerial orthophotos with
pixel-level masks for 5 classes:

| Index | Class |
|---|---|
| 0 | background |
| 1 | building |
| 2 | woodland |
| 3 | water |
| 4 | road |

The images are cut into non-overlapping 512×512 patches with the dataset's own `split.py`
(edge tiles that aren't a full 512×512 are dropped). The dataset's `train.txt`, `val.txt` and
`test.txt` list the patches for each split:

| Split | Patches |
|---|---|
| Train | 7,470 |
| Val | 1,602 |
| Test | 1,602 |

Masks are single-channel images of class indices (0-4).

---

## Architecture

A standard U-Net, written layer by layer (`model.py`):

- **DoubleConv:** `Conv3×3 → BatchNorm → ReLU → Conv3×3 → BatchNorm → ReLU` (padding 1, so spatial size is unchanged)
- **Down:** `MaxPool 2×2 → DoubleConv`
- **Up:** `bilinear Upsample ×2 → concatenate the matching encoder feature map (skip connection) → DoubleConv`
- **Output:** `1×1 Conv` mapping 64 channels to 5 class scores per pixel

Shapes for a 512×512 input:

```
Input                         (3,    512, 512)
DoubleConv                    (64,   512, 512)  ─────────────┐ skip
Down 1                        (128,  256, 256)  ───────────┐ │ skip
Down 2                        (256,  128, 128)  ─────────┐ │ │ skip
Down 3                        (512,   64,  64)  ───────┐ │ │ │ skip
Down 4 (bottleneck)           (1024,  32,  32)         │ │ │ │
Up 1  (concat 512)            (512,   64,  64)  ◄──────┘ │ │ │
Up 2  (concat 256)            (256,  128, 128)  ◄────────┘ │ │
Up 3  (concat 128)            (128,  256, 256)  ◄──────────┘ │
Up 4  (concat 64)             (64,   512, 512)  ◄────────────┘
1×1 Conv                      (5,    512, 512)
```

Because the network is fully convolutional, it is trained on 256×256 crops and evaluated on
full 512×512 patches.

---

## Training

### Baseline (`train.py`)

| Setting | Value |
|---|---|
| Loss | CrossEntropy + Dice (equal weight) |
| Optimizer | Adam, lr 3e-4 |
| Scheduler | ReduceLROnPlateau (patience 3, factor 0.5) on validation loss |
| Epochs | 10 |
| Batch size | 4 |
| Training input | random 256×256 crop, random horizontal and vertical flip (crop and flip applied identically to image and mask) |
| Normalisation | per-channel mean/std (the standard ImageNet constants; these are only scaling values, no pretrained weights are used) |
| Validation | fixed random sample of 200 val patches, full 512×512, no augmentation |
| Checkpoint | best validation mIoU (epoch 8) |

### v2 (`train_v2.py`)

Starts from the baseline's epoch-8 checkpoint and trains 5 more epochs:

| Setting | Value |
|---|---|
| Loss | **class-weighted** CrossEntropy + Dice (Dice unweighted) |
| Class weights | inverse square root of pixel frequency, normalised to mean 1: `[0.254, 2.096, 0.337, 0.760, 1.553]` for background, building, woodland, water, road (frequencies estimated from 2,000 random training masks, `class_weights.py`) |
| Optimizer | Adam, lr 1e-4 |
| Scheduler | cosine annealing over 5 epochs |
| Checkpoint | best validation mIoU (epoch 3) |

**Why Dice and class weights:** pixel accuracy is dominated by common classes, so rare
classes (building, road, water) are easy for plain cross-entropy to neglect. Dice is computed
per class, and the weights further raise the cost of missing rare classes.

Training took roughly 15-17 minutes per epoch on a laptop RTX 2050 (4 GB).

![Training curves](results_v2/training_curves.png)

*Panels 1 and 2 are on different scales (v2's loss is class-weighted), so compare only
panel 3. v2 is initialised from the baseline's epoch-8 weights, so its epoch 1 is not
comparable with the baseline's epoch 1. Validation mIoU is a per-batch approximation on 200
patches and is noisy. The test table above is the reliable comparison.*

---

## Evaluation

`evaluate.py` runs the chosen checkpoint once over the full test set and builds a 5×5 pixel
confusion matrix. IoU for class *c* is `TP / (TP + FP + FN)` read from that matrix. The test
set was used once per model, and the checkpoints were chosen on validation mIoU.

### Confusion matrices (rows are true class, normalised per row)

| True class | Baseline recall | v2 recall | Main confusion in v2 |
|---|---|---|---|
| background | 0.89 | 0.90 | woodland 0.05 |
| building | 0.29 | 0.54 | road 0.28, background 0.16 |
| woodland | 0.89 | 0.91 | background 0.09 |
| water | 0.73 | 0.64 | background 0.29 |
| road | 0.44 | 0.58 | background 0.24, woodland 0.12 |

Baseline: ![Baseline confusion matrix](results_baseline/confusion_matrix.png)
v2: ![v2 confusion matrix](results_v2/confusion_matrix.png)

Observations from the matrices:

- Building and road recall rose substantially in v2 (0.29 → 0.54 and 0.44 → 0.58), and
  background recall did not drop.
- Building pixels predicted as road stayed at about 0.27-0.28 in both models. I did not
  investigate why.
- Water recall fell (0.73 → 0.64) while water IoU rose (0.492 → 0.542). IoU also penalises
  false positives, so the matrix alone doesn't show how the model's water predictions changed.

### Example predictions (6 test patches, fixed random seed)

![v2 predictions](results_v2/predictions.png)

*Columns: image, ground truth, prediction. Grey = background, red = building, green = woodland,
blue = water, yellow = road. These six patches illustrate the metrics; they are not a
representative sample.*

What is visible in these patches, for both models:

- Large woodland regions are segmented well.
- A thin diagonal road is found only as a broken line of dashes.
- One patch with tree shadows has blue (water) predictions in the shaded area and misses the
  road. I only looked at one example, so I make no claim about the cause.

Baseline predictions are in `results_baseline/predictions.png`.

---

## Limitations

- **Undertrained.** The baseline ran for 10 epochs, and its validation loss was still falling.
  v2 added 5 epochs. Neither model was trained to convergence.
- **Small-batch, crop-based training.** Batch size 4 on 256×256 crops was chosen to fit in my personal 4 GB
  of GPU memory.
- **Patches from the same source image appear in every split.** The dataset's split lists
  patches, not whole images, so neighbouring patches of one scene can be in both train and test.
  This can inflate the scores compared with a split by scene.
- **Validation mIoU is approximate.** It averages per-batch IoU on 200 patches. Test metrics are
  exact.
- **Single run per model**, with no repeated seeds, so differences of about 0.01 are not
  meaningful.
- **Weak classes.** Building (0.31) and road (0.28) IoU are still low, and thin roads are
  fragmented.

---

## Possible next steps that can be taken in future 

- Train longer with a proper schedule, and measure how much of v2's gain comes from the extra
  epochs versus the class weights (run the weighted loss from scratch, or extend the unweighted
  baseline by 5 epochs).
- Test-time augmentation (averaging predictions over flips).
- A larger batch size, for example with mixed precision or gradient accumulation.

---

## Project Structure

```
├── dataset.py          # LandCoverDataset (joint crop/flip of image and mask), split loading
├── model.py            # U-Net: DoubleConv, Down, Up
├── utils.py            # IoU metric and Dice loss
├── train.py            # baseline training
├── class_weights.py    # estimates class frequencies and loss weights
├── train_v2.py         # v2: continue from baseline with weighted loss and cosine LR
├── evaluate.py         # exact test metrics, confusion matrix, predictions, training curves
├── results_baseline/   # baseline metrics and plots
├── results_v2/         # v2 metrics and plots
└── requirements.txt
```

---

## Quick Start

```bash
git clone https://github.com/Anshika-Goyal14/aerial-image-segmentation
cd aerial-image-segmentation
pip install -r requirements.txt

python3 train.py              # baseline
python3 class_weights.py      # class-weight estimate
python3 train_v2.py           # v2 (loads checkpoints/best_unet.pth)

# set CKPT and OUT_DIR at the top of evaluate.py, then:
python3 evaluate.py           # test metrics, confusion matrix, predictions
python3 evaluate.py plots     # training curves
```

The baseline results in `results_baseline/` were produced by an earlier version of
`evaluate.py` that computes the same metrics and saves to `outputs/`.

---

## Credits

Dataset: Boguszewski et al., *LandCover.ai: Dataset for Automatic Mapping of Buildings,
Woodlands, Water and Roads from Aerial Imagery* (CVPR Workshops, 2021).
U-Net: Ronneberger, Fischer and Brox, *U-Net: Convolutional Networks for Biomedical Image
Segmentation* (MICCAI, 2015).
