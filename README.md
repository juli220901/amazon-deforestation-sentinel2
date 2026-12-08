# Amazon Deforestation from Sentinel-2

How much rainforest disappeared around **São Félix do Xingu** (Pará, Brazil), one of the most deforested municipalities in the Amazon, between 2018 and 2024? This project answers that with Sentinel-2 satellite imagery. It downloads the scenes, fine-tunes a segmentation network pretrained on BigEarthNet, and compares two change-detection methods: NDVI thresholding and CNN segmentation.

![Sentinel-2 tile T22MCU in July 2018 and July 2024](docs/images/rgb_2018_2024.jpg)

*Tile T22MCU (110 × 110 km) in the dry season of 2018 and 2024. The cleared land in the south grows along the edges of existing clearings and roads.*

## Results

| | Forest 2018 | Forest 2024 | Relative loss | Area lost |
| --- | ---: | ---: | ---: | ---: |
| NDVI threshold (Otsu, 0.665) | 79.9 % | 74.6 % | 6.7 % | **635 km²** |
| CNN segmentation (ResNet-18 + skip decoder) | 83.0 % | 76.3 % | 8.1 % | **799 km²** |

Both methods tell the same story and differ mainly in where they draw the forest boundary. The CNN gives spatially coherent masks and needs no scene-specific calibration. NDVI masks are speckled even inside intact forest and depend on a single threshold. That threshold only works if the Sentinel-2 reflectance offset is corrected first.

![Forest masks 2018 vs 2024, NDVI and CNN](docs/images/forest_masks.png)

## Approach

The work is split into three notebooks:

### 1. Finding and downloading comparable scenes ([Task_1](notebooks/Task_1.ipynb))

- Queries the Copernicus Data Space OData API for Level-2A products over the municipality: 20–30 July, under 0.5 % cloud cover, and only tiles present in both years.
- Compares the footprints of both years:
  - Each year has 25 tiles, but only 137,437 km² overlap (IoU 57 %).
  - Thirteen tiles were captured from a different orbit in 2024, so they cover different areas than in 2018.
  - Tile T22MCU uses the same orbit in both years, so it was selected for the analysis.
- Downloads only the 10 bands that are needed via the S3 interface and renders true-colour composites.

### 2. Forest segmentation with transfer learning ([Task_2](notebooks/Task_2.ipynb))

- Starts from a ResNet-18 encoder pretrained on [BigEarthNet v2](https://huggingface.co/BIFOLD-BigEarthNetv2-0/resnet18-s2-v0.2.0) and fine-tunes it on 120 × 120 px forest/non-forest patches from the Amazon.
- Builds the pipeline in PyTorch Lightning:
  - LMDB-backed dataset with on-the-fly augmentation (8 orientations).
  - 70/15/15 split.
  - Early stopping on validation mIoU.
- Compares two decoders:

| Decoder | Trainable params | Test mIoU | Test loss |
| --- | ---: | ---: | ---: |
| FCN (bilinear upsampling from the 4 × 4 bottleneck) | 1.6 M | 0.678 | 0.224 |
| U-Net-style decoder with skip connections | 1.07 M | **0.892** | **0.061** |

The skip decoder is better because of its architecture, not because it is bigger. After one epoch it already beats the best result the baseline reaches in its whole run. The bottleneck feature map is only 4 × 4. Skip connections feed the encoder's 8 × 8, 15 × 15 and 30 × 30 feature maps back into the decoder, which recovers narrow riverside forest corridors, small forest islands and jagged clearing edges.

![Training curves](docs/images/training_curves.png)

<p align="center"><img src="docs/images/fcn_vs_skip.png" width="520" alt="Input, ground truth, FCN and skip predictions"></p>

An additional run without augmentation reached almost the same scores (0.688 / 0.893), so the augmentation made no measurable difference on this dataset. Its logs are in [`logs/`](logs/).

### 3. Bitemporal change detection ([Task_3](notebooks/Task_3.ipynb))

- Cuts both scenes into a grid of 91 × 91 = 8,281 patches. Each year's stack is about 2.4 GB of 10-band data, stored as one memory-mapped array so it is never fully loaded into RAM.
- **NDVI:**
  - Applies the L2A reflectance offset from the product metadata.
  - Uses one Otsu threshold computed on the combined histogram of both years, so differences in lighting or season are not counted as forest change.
- **CNN:** Runs the fine-tuned skip model on every patch and applies argmax, which equals a 0.5 threshold on the forest probability.
- Selects the patches with the largest loss, the largest regrowth and the biggest disagreement between the methods automatically and compares them side by side:

![Six representative patches](docs/images/patch_examples.png)

The notebook ends with a discussion of robustness, sensitivity to haze and domain shift, and possible improvements to both methods.

## Tech stack

Python 3.12 · PyTorch · PyTorch Lightning · Hugging Face Hub · rasterio · GeoPandas · NumPy · boto3 (S3) · LMDB · uv

## Running it

```bash
# Python 3.12 + uv (https://docs.astral.sh/uv/)
uv sync --extra cpu          # or --extra cuda124 / cuda118
cp .env.example .env         # add your Copernicus Data Space S3 credentials
uv run jupyter lab notebooks/
```

**Data:**
- The Sentinel-2 scenes are downloaded in Task 1. You need a free [Copernicus Data Space](https://dataspace.copernicus.eu) account and its [S3 credentials](https://documentation.dataspace.copernicus.eu/APIs/S3.html).
- The fine-tuning dataset (`data/images.lmdb`, `data/mask.lmdb`) is not part of this repository. It was provided by the course and is derived from the [Kaggle deforestation detection dataset](https://www.kaggle.com/datasets/akhilchibber/deforestation-detection-dataset).
- Downloaded scenes, intermediate arrays (`output/`) and checkpoints (`models/`) add up to about 13 GB and are not versioned. The training logs in `logs/` are enough to reproduce the training-curve plots.

## Project structure

```
notebooks/
  Task_1.ipynb   scene search, footprint analysis, download, RGB composites
  Task_2.ipynb   dataset, FCN and skip decoders, training, evaluation
  Task_3.ipynb   patching, NDVI and CNN change detection, analysis
logs/            Lightning CSV logs of all training runs
docs/images/     figures used in this README
```

## Background

Mini-project of the course *Image Processing and Learning for Earth Observation* at TU Berlin (Remote Sensing Image Analysis group, summer term 2026). The task description and the BigEarthNet model wrapper were provided by the course.
