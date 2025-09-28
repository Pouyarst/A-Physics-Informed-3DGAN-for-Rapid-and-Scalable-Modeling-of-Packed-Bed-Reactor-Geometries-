# Packed-Bed PointCloud GAN

This project converts the original voxel 3DGAN into a point-cloud GAN that generates valid packed-bed reactors: exactly **648 sphere centers (x,y,z)** per sample. It includes physics-inspired regularizers and saves voxelized preview plots every 10 epochs and model checkpoints every 50 epochs.

## Data
Place your reactor files in a folder (default: `/mnt/data`). Accepted formats per reactor:
- `*.xlsx` with columns `X, Y, Z` (optionally an `Object Name` column)
- `*.csv` with headers `X,Y,Z`
- `*.npy` with shape `(648,3)`

Example uses `/mnt/data/packed1.xlsx` automatically.

## Train
```bash
python main.py --input_dir /mnt/data --output_dir /mnt/data/output --n_epochs 300 --batch_size 8
```
Key defaults:
- Saves **voxel plots** every `--image_save_step` (default 10 epochs) to `/mnt/data/output/image/PointCloudGAN_.../`
- Saves **checkpoints** every `--pickle_step` (default 50 epochs) to `/mnt/data/output/pickle/PointCloudGAN_.../`

## Sample
After training (or with a given generator weight file):
```bash
python main.py --test true --num_samples 10 --gen_weights_path /mnt/data/output/pickle/PointCloudGAN_.../G_050.pkl
```
Outputs CSV/NPY point clouds and a voxelized preview plot for each sample.

## Notes
- Points are **normalized to [-1,1]** internally; the generator outputs normalized coordinates.
- Regularizers encourage realistic spacing and boundaries:
  - `--target_d_norm` (default ~0.095) roughly matches the median nearest-neighbor spacing observed in your data after normalization.
  - `--min_d_norm` ensures no overlaps (soft penalty).
  - Adjust the `lambda_*` weights if you need stronger constraints.
