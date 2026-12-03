# SYSU-Shape AC-GAN

## Model and experiment settings

The model generates 64×64 RGB images of airplanes, bicycles, boats, cars, and motorbikes. It keeps the AC-GAN objective. The generator receives 100 noise values and a class label. The discriminator scores both realism and class, and the generator learns to satisfy both tasks.

| Part | Implementation |
| --- | --- |
| Data | Crop around the annotated objects with a small margin and resize to 64×64. Use the supplied split of 1,234 training and 307 validation photos. |
| Generator | Use standard BatchNorm for the live demo. The earlier improved model uses conditional BatchNorm at 4×4, 8×8, and 16×16. |
| Training augmentation | Apply differentiable translations of up to 4 pixels and horizontal flips with 25% probability to real and generated images seen by the discriminator. |
| Checkpoint | Use the exponential moving average of generator weights for sampling, with decay 0.999. |
| Inference | The live demo uses truncation at ±1.0. Training and the earlier main comparison use standard Gaussian noise. |

The matched plain AC-GAN baseline uses the same crop, data split, and training budget. It uses standard BatchNorm and trains without augmentation or EMA. Both models train with standard Gaussian noise.

## Evaluation

The standard-noise comparison reports FID, KID, and Inception Score overall and per class, along with an independent classifier's class agreement. It compares 512 generated images with the 307 validation photos overall and uses 256 generated images per class. Inception weights download on first evaluation. Use `--inception-weights PATH` with a local copy and `--data-dir PATH` if your dataset is elsewhere.

In the matched seed-2026 run, the improved CBN-on model reduced KID from 0.1511 to 0.0745 and increased classifier agreement from 27.4% to 77.2% under standard sampling.

## Reproduce the earlier 64px full-image experiments

Use the environment from the [local setup](#local-windows-powershell). Run these commands from the repository root.

```bash
python train_cbn.py --variant original --seed 42 --output runs/original_acgan/plain_64/seed42
python train_cbn.py --variant cbn --seed 42 --output runs/cbn/seed42
```

The original 64px run uses 6,000 updates. The CBN run uses 12,000 updates and EMA decay 0.999. Repeat with `--seed 123` for the second seed. Choose a fresh output folder for every training run. Both load the same relative `sysu_split.json` with 1,234 training images and 307 validation images. The default dataset is `sysu-shape-dataset/`. Use `--data-dir PATH` if you keep the dataset elsewhere.

```bash
python evaluate_cbn.py runs/original_acgan/plain_64/seed42/model_6000.pt runs/cbn/seed42/model_12000.pt --output runs/evaluation_seed42
python train_cbn.py --checkpoint runs/cbn/seed42/model_12000.pt --output runs/generated_seed42
```

Evaluation saves FID, KID, Inception Score, classifier agreement, and a grid of real validation images alongside matched-noise generated images. It downloads the standard torch-fidelity Inception weights on first use. For an offline run, pass a local copy with `--inception-weights PATH`. The sampling command uses EMA when the checkpoint contains it. `random_class` samples labels at random from the five classes.

## Original 128px implementation

```bash
python main.py --architecture paper --image-size 128 --epochs 100 --output runs/original_acgan/paper_128
```

The original model reconstructs the paper appendix architecture for this dataset, with the non-saturating generator loss by default. Use `--g-loss minimax` for the main-text objective. [AC-GAN paper](https://proceedings.mlr.press/v70/odena17a.html)

## Saved results

- [Original 128px sample grid](results/original/paper128.png)
- [Matched-noise comparison with real images, seed 42](results/seed42/comparison.png) and [metrics](results/seed42/metrics.json)
- [Matched-noise comparison with real images, seed 123](results/seed123/comparison.png) and [metrics](results/seed123/metrics.json)
- [Matched plain vs improved AC-GAN](results/matched_acgan/comparison.png) and [overall and per-class metrics](results/matched_acgan/scores.csv)
- Paper figure for the matched run [PNG](results/metrics_comparison.png) · [PDF](results/metrics_comparison.pdf)
- [Three generation modes and 30 sample images](results/generation/) · [metrics](results/generation/metrics.json)
- [Discriminator ablation](results/discriminator/comparison_crop64_hflip0.25_seed2026_step12000.png) · [overall and per-class scores](results/discriminator/scores.csv)

The seed-42 and seed-123 grids show the archived 6,000-step full-image baseline and the 12,000-step CBN run. Full local checkpoints, samples, and logs are in the Git-ignored `runs/` directory.

Run `python plot_results.py` to regenerate the paper figure from the saved seed-2026 matched scores, or `python plot_results.py --per-class` for a five-class FID, KID, and IS comparison. The plain and improved models both trained for 12,000 updates on the same 64×64 crops. Overall FID, KID, and IS use 512 generated images per model and 307 validation photos as the reference for FID and KID. Class hit rate is balanced across the five classes, with 256 generated images per class. To plot newly evaluated checkpoints, pass the new scores CSV as an argument.

## Run the project

For the live demo, use the **CBN-off AC-GAN with the auxiliary classifier**, trained for
12,000 updates with seed 2026. The script loads its EMA generator weights from
`runs/discriminator/seed2026/auxiliary/model_12000.pt` and uses `--truncation 1.0`.
This checkpoint had the lowest FID (127.05) and KID (0.0474) and the highest class hit
rate (90.16%) in the [discriminator comparison](results/discriminator/scores.csv).
The [demo quick start](DEMO.md) shows how to generate two images per class
alongside two real photos.

Both workflows use the dataset and split in this repository. The earlier CBN-on
model for the main report comparison is saved at `runs/current/model_12000.pt`.

There are two ways to generate without specifying a class at the command line.

- **Random-class AC-GAN** reuses the trained conditional checkpoint. The script draws a label uniformly from the five classes for each image and supplies that label to the generator. Ten random draws may repeat or omit classes. Change `--seed` for new draws.
- **Unconditional GAN (DCGAN)** trains a separate model on the same images without class labels. At inference its generator receives only noise. Use this model for the unconditional comparison in the report.

### Local (Windows PowerShell)

1. From the repository root, activate your Python environment and install a PyTorch build for your hardware. Install the requirements once and set the CUDA variable in each training shell.

   ```powershell
   python -m pip install -r requirements.txt
   $env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
   ```

2. Train the live-demo model if its checkpoint is missing.

   ```powershell
   python train.py --framing crop64 --no-cbn --discriminator auxiliary --seed 2026 --steps 12000 --horizontal-flip-prob 0.25 --deterministic --output runs/discriminator/seed2026/auxiliary
   ```

3. Generate the five-class demo and open the figure. If the checkpoint is stored elsewhere, pass `--checkpoint "PATH_TO_MODEL.pt"`. Use `--data-dir PATH` if you moved the dataset.

   ```powershell
   python demo.py --checkpoint runs/discriminator/seed2026/auxiliary/model_12000.pt --truncation 1.0
   Invoke-Item 'runs/demo/five_classes/real_vs_generated.png'
   ```

   To show a single class, run `python demo.py --class-name bicycle --seed 17` and open `runs/demo/bicycle/real_vs_generated.png`. Valid classes are `airplane`, `bicycle`, `boat`, `car`, and `motorbike`. Change `--seed` to draw new samples.

4. To reproduce the earlier CBN-on comparison, train each model only if its checkpoint is missing. The separate `1.5` evaluation reproduces the earlier CBN-on truncation setting.

   ```powershell
   python train.py --framing crop64 --seed 2026 --steps 12000 --horizontal-flip-prob 0.25 --deterministic --output runs/current
   python train.py --framing crop64 --seed 2026 --steps 12000 --plain-acgan --deterministic --output runs/plain_acgan
   python evaluate.py runs/plain_acgan/model_12000.pt runs/current/model_12000.pt --output runs/evaluation
   python evaluate.py runs/current/model_12000.pt --truncation 1.5 --output runs/evaluation_truncated
   ```

5. Generate ten images with random-class AC-GAN or the separately trained unconditional GAN. Both use standard Gaussian noise for this workflow. These commands reproduce the sampling settings of the report's original generation-mode comparison.

   ```powershell
   # Random-class AC-GAN
   python train.py --checkpoint runs/current/model_12000.pt --random-class --seed 2026 --output runs/demo/random_class

   # Unconditional GAN
   python train.py --framing crop64 --unconditional --seed 2026 --steps 12000 --deterministic --output runs/unconditional
   python train.py --checkpoint runs/unconditional/model_12000.pt --output runs/demo/unconditional
   ```

   Skip unconditional training if `runs/unconditional/model_12000.pt` already exists. For the conditional versus unconditional metrics, pass the conditional checkpoint first to `evaluate.py`.

6. Export the three-way comparison using both trained checkpoints.

   ```powershell
   python compare_generation.py
   ```

   [Results](results/generation/) include 10 PNGs per mode, a [comparison figure](results/generation/comparison.png), and [metrics.json](results/generation/metrics.json). The four metrics are FID, KID, Inception Score, and balanced class agreement. Class agreement is `null` for the noise-only GAN because it has no target labels. Classifier-predicted category counts are reported for all three modes. The metrics use 512 generated samples per mode, and specified-class generation also has per-class results.

### Discriminator ablation (PowerShell)

Train the three variants from scratch with the same CBN-off generator, seed,
64×64 crops, 4-pixel translation, 25% horizontal flip, and EMA.
`auxiliary` keeps the AC-GAN classifier. `image-only` removes the auxiliary
head. `class-conditional` gives the image and label to a real/fake discriminator.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$run = 'runs/discriminator/seed2026'
$variants = @('auxiliary', 'image-only', 'class-conditional')
foreach ($mode in $variants) {
    python train.py --no-cbn --discriminator $mode --framing crop64 --seed 2026 --steps 12000 --horizontal-flip-prob 0.25 --deterministic --output "$run/$mode"
}
$checkpoints = $variants | ForEach-Object { "$run/$_/model_12000.pt" }
python evaluate.py @checkpoints --truncation 1.0 --output results/discriminator
```

Training uses standard Gaussian noise. Evaluation uses truncation at 1.0
for all three checkpoints and saves `scores.csv`, per-model `metrics.json`
files, and a matched-noise grid with real validation photos in `results/discriminator/`. The final checkpoints and training logs are in `runs/discriminator/seed2026/`.

### Rivanna (Bash)

1. Open [UVA Open OnDemand](https://ood.hpc.virginia.edu) and select **Clusters → HPC Shell Access**. Clone the repository inside the team folder. If `code` is already a clone, run `git -C code pull --ff-only` from the team folder.

   ```bash
   cd /standard/mlia/MLIA-ACGAN
   git clone https://github.com/yideng-Cedric/MLIA-ACGAN.git code
   ```

2. Request one GPU using the course allocation and wait for the compute shell to open.

   ```bash
   ijob -A mlia -p interactive --gres=gpu:1 -c 4 --mem 8192 -t 01:00:00
   ```

3. Load the UVA PyTorch container once in the GPU job shell.

   ```bash
   cd /standard/mlia/MLIA-ACGAN/code
   module load apptainer pytorch/2.9.0
   image="$CONTAINERDIR/pytorch-2.9.0.sif"
   export APPTAINERENV_CUBLAS_WORKSPACE_CONFIG=:4096:8
   ```

4. Use the live-demo checkpoint at `runs/discriminator/seed2026/auxiliary/model_12000.pt`. If it is only on your computer, upload it to that path in the `code` directory with Open OnDemand. The `runs/` directory is Git-ignored. If the checkpoint is unavailable, train it in the GPU job.

   ```bash
   apptainer exec --nv "$image" python -u train.py \
     --framing crop64 --no-cbn --discriminator auxiliary --seed 2026 --steps 12000 \
     --horizontal-flip-prob 0.25 --deterministic \
     --output runs/discriminator/seed2026/auxiliary
   ```

5. Run the demo in the same shell. Open `/standard/mlia/MLIA-ACGAN/code/runs/demo/five_classes/real_vs_generated.png` in the Open OnDemand file browser.

   ```bash
   apptainer exec --nv "$image" python demo.py \
     --checkpoint runs/discriminator/seed2026/auxiliary/model_12000.pt --truncation 1.0
   ```

6. To reproduce the report's original generation modes, use the CBN-on checkpoint from [the local reproduction steps](#local-windows-powershell). The PNGs go to `runs/demo/random_class/` and `runs/demo/unconditional/`.

   ```bash
   # Random-class AC-GAN
   apptainer exec --nv "$image" python train.py --checkpoint runs/current/model_12000.pt \
     --random-class --seed 2026 --output runs/demo/random_class

   # Unconditional GAN
   apptainer exec --nv "$image" python -u train.py --framing crop64 --unconditional \
     --seed 2026 --steps 12000 --deterministic --output runs/unconditional
   apptainer exec --nv "$image" python train.py --checkpoint runs/unconditional/model_12000.pt \
     --output runs/demo/unconditional
   ```
