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

## Parameter reference

The tables cover the 64×64 crop experiments run with [`train.py`](train.py).
**CLI** settings can be changed in the command. **Code** settings are fixed in
the current scripts. Each training run writes its settings to `config.json`
and stores the model configuration in the checkpoint. When loading a checkpoint,
the scripts use its saved architecture. Training settings apply to new runs.

### Training

| Parameter | Report setting | Where to change it |
| --- | --- | --- |
| Training seed and updates | Seed `2026`, `12000` updates for the main comparison and discriminator ablation | **CLI** in [`train.py`](train.py) using `--seed 2026 --steps 12000`. Defaults are `42` and `12000`. |
| Image preprocessing | `crop64` (default). `full64` resizes the full image. Both use bilinear resizing. | **CLI** `--framing crop64` or `--framing full64`. Crop margin (`10%` of the object box width or height on each side before fitting the crop) and interpolation are **code** in `crop_box()` and `image_tensor()` in [`train.py`](train.py). |
| Dataset and split | `sysu-shape-dataset/`, with 1,234 training and 307 validation images | **CLI** `--data-dir PATH` changes the dataset location. The split and class order are defined in [`sysu_split.json`](sysu_split.json). |
| CBN | On for the earlier improved AC-GAN (the default), off for the final demo model and discriminator ablation | **CLI** `--no-cbn` in [`train.py`](train.py) switches to standard BatchNorm while retaining augmentation and EMA. CBN layer placement is **code** in `ConditionalGenerator` in [`train_cbn.py`](train_cbn.py). |
| Discriminator | `auxiliary` for AC-GAN (default), `image-only` for the no-head ablation, `class-conditional` for cGAN | **CLI** `--discriminator` in [`train.py`](train.py). The variants share the conditional G. D is defined in [`train_cbn.py`](train_cbn.py) and [`ablation_models.py`](ablation_models.py). |
| Plain and unconditional baselines | Plain AC-GAN keeps the auxiliary head and uses standard BatchNorm without augmentation or EMA. Unconditional GAN uses noise alone. | **CLI** `--plain-acgan` or `--unconditional` in [`train.py`](train.py). |
| Horizontal flip and translation | `0.25` flip probability (CLI default `0.0`), translation up to `4` pixels in each direction in the improved runs | **CLI** `--horizontal-flip-prob 0.25` and `--no-translation` in [`train.py`](train.py). |
| Batch size and optimizer | Batch size `32`; Adam for G and D with learning rate `0.0002` and betas `(0.5, 0.999)` | **Code** `BATCH_SIZE` in [`train_cbn.py`](train_cbn.py) and the two Adam calls in `train()` in [`train.py`](train.py). |
| Resolution and latent dimension | `64×64` RGB; `100`-dimensional Gaussian noise | **Code** `IMAGE_SIZE`, `SIZE_Z` in [`train.py`](train.py) and the matching network layers in [`train_cbn.py`](train_cbn.py). Changing either requires corresponding architecture changes and new weights. |
| Auxiliary loss and EMA | Class cross-entropy has weight `1` per term in AC-GAN. EMA decay `0.999`, with BatchNorm recalibrated over `32` batches of `32` before saving EMA weights. | **Code** loss terms and calibration calls in `train()` in [`train.py`](train.py); `EMA_DECAY` and the conditional calibration routine in [`train_cbn.py`](train_cbn.py). |
| Determinism and output | Deterministic kernels for the seed-2026 runs. Checkpoints at steps `4000`, `8000`, and `12000`. | **CLI** `--deterministic` and `--output PATH` in [`train.py`](train.py). The `4000`-step save interval is **code** in `train()`. Use the CUDA environment settings shown in the commands below. |

### Inference and evaluation

| Parameter | Default or report setting | Where to change it |
| --- | --- | --- |
| Checkpoint | Demo defaults to `runs/discriminator/seed2026/auxiliary/model_12000.pt` | **CLI** `--checkpoint PATH` in [`demo.py`](demo.py) or [`train.py`](train.py) for generation. Pass checkpoint paths as positional arguments to [`evaluate.py`](evaluate.py). The loader chooses EMA weights when available. |
| Truncation | `1.0` for the live demo and discriminator ablation; `0.0` for the earlier main comparison; `1.5` for the earlier truncation experiment | **CLI** `--truncation` in [`demo.py`](demo.py), [`train.py`](train.py) with `--checkpoint`, or [`evaluate.py`](evaluate.py) for a conditional model. Demo defaults to `1.0`; the other two default to `0.0` (standard Gaussian). This is a sampling setting. |
| Class and demo seed | All five classes by default, two images per class; demo noise seed `62077` | **CLI** `--class-name bicycle`, `--seed SEED`, and `--output PATH` in [`demo.py`](demo.py). Use `--random-class --seed SEED` with `train.py --checkpoint` to let the script draw labels. |
| Evaluation samples and noise | `512` generated images overall, `256` per class; evaluation noise seeds `1234` overall and `56017` per class | **Code** `N_OVERALL` and `N_CLASS` in [`evaluate.py`](evaluate.py). **CLI** `--overall-noise-seed` and `--class-noise-seed` in the same script. |
| Metric and classifier settings | KID uses `100` subsets, up to `64` samples overall or `32` per class; IS uses `10` splits. Class hit rate uses balanced logistic regression on frozen Inception v3 features. | **Code** `metrics()` and `evaluate()` in [`evaluate.py`](evaluate.py). **CLI** `--inception-weights PATH` selects a local copy of the Inception weights. |
| Three-mode comparison | Standard Gaussian noise, noise seed `1234`, random label seed `2026`, per-class noise seed `56017` | **Code** `NOISE_SEED`, `LABEL_SEED`, and `EXAMPLE_SEED` in [`compare_generation.py`](compare_generation.py). **CLI** `--conditional PATH`, `--unconditional PATH`, and `--output PATH` select its checkpoints and output directory. `--truncation 1.0` applies to the two AC-GAN modes. |
| Real reference and outputs | Bundled validation split by default; external SYSU-Shape test sets work through `--test-dir` | **CLI** `--test-dir PATH` and `--output PATH` in [`evaluate.py`](evaluate.py). Matching `.mat` annotations enable the model's `crop64` preprocessing. See [test set layout](DEMO.md#evaluate-on-your-own-test-set). |

For the archived 64×64 full-image runs, [`train_cbn.py`](train_cbn.py)
takes `--variant`, `--seed`, and `--steps`. The separate 128×128 implementation
uses `CONFIG` in [`main.py`](main.py), with CLI overrides including
`--architecture`, `--image-size`, `--batch-size`, `--epochs`, and `--g-loss`.

## Three-seed component and sampling studies

[Experiment settings, results, and reproduction commands](experiments/README.md) cover the CBN, translation, and raw/EMA ablations, the five-threshold truncation sweep, the six resize configurations, and seven BatchNorm recalibration schedules. The saved results include per-run metrics, per-class scores, and three-seed means and standard deviations. [Report additions](experiments/report_additions.tex) provide the methods, results, and Youngwoong Kim's contribution statement.

Use `--no-cbn` or `--no-translation` with `train.py` for the component controls. Use `evaluate.py --compare-ema` to compare raw and EMA weights from the same conditional checkpoint with matched noise and BatchNorm recalibration. These options also work with the discriminator variants and external test-set evaluation.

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
- Final model results · [by-class comparison](results/final_model/by_class.png) · [three generation modes](results/final_model/generation_modes_compact.png) · [generation metrics](results/final_model/generation_metrics.json) · [plain AC-GAN scores at truncation 1.0](results/final_model/plain_acgan_scores.csv)
- [Discriminator truncation comparison](results/discriminator_truncation/scores.csv) · [matched-noise AC-GAN samples](results/discriminator_truncation/comparison.png)

The seed-42 and seed-123 grids show the archived 6,000-step full-image baseline and the 12,000-step CBN run. The repository includes six final checkpoints under `runs/` for the live demo, generation modes, and report comparisons. Intermediate checkpoints, training logs, and generated outputs stay local.

Run `python plot_results.py` to regenerate the paper figure from the saved seed-2026 matched scores, or `python plot_results.py --per-class` for a five-class FID, KID, and IS comparison. The plain and improved models both trained for 12,000 updates on the same 64×64 crops. Overall FID, KID, and IS use 512 generated images per model and 307 validation photos as the reference for FID and KID. Class hit rate is balanced across the five classes, with 256 generated images per class. To plot newly evaluated checkpoints, pass the new scores CSV as an argument.

## Run the project

### Pretrained checkpoints

These checkpoints are included in the repository. Paths are relative to the
repository root (`/standard/mlia/MLIA-ACGAN/code` in the Rivanna setup below).

| Model | Checkpoint |
| --- | --- |
| Final AC-GAN (auxiliary classifier, CBN off, EMA) | [`runs/discriminator/seed2026/auxiliary/model_12000.pt`](runs/discriminator/seed2026/auxiliary/model_12000.pt) |
| AC-GAN ablation without the auxiliary head | [`runs/discriminator/seed2026/image-only/model_12000.pt`](runs/discriminator/seed2026/image-only/model_12000.pt) |
| Standard cGAN | [`runs/discriminator/seed2026/class-conditional/model_12000.pt`](runs/discriminator/seed2026/class-conditional/model_12000.pt) |
| Plain AC-GAN | [`runs/plain_acgan/model_12000.pt`](runs/plain_acgan/model_12000.pt) |
| Earlier improved AC-GAN (CBN on) | [`runs/current/model_12000.pt`](runs/current/model_12000.pt) |
| Unconditional GAN (DCGAN) | [`runs/unconditional/model_12000.pt`](runs/unconditional/model_12000.pt) |

`demo.py` defaults to the final AC-GAN and truncation at 1.0. The
`image-only` ablation still takes noise and a class label in the generator.
Its discriminator receives only the image and predicts real or fake.
Both networks are trained without classification loss. The standard cGAN
instead gives the discriminator the image and its class label.

See [DEMO.md](DEMO.md) for generation without reference photos and
evaluation on your own class-labeled test set with `--test-dir`.

There are two ways to generate without specifying a class at the command line.

- **Random-class AC-GAN** reuses the trained conditional checkpoint. The script draws a label uniformly from the five classes for each image and supplies that label to the generator. Ten random draws may repeat or omit classes. Change `--seed` for new draws.
- **Unconditional GAN (DCGAN)** trains a separate model on the same images without class labels. At inference its generator receives only noise. Use this model for the unconditional comparison in the report.

### Local (Windows PowerShell)

1. From the repository root, activate your Python environment and install a PyTorch build for your hardware. Install the requirements once.

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Generate the five-class demo from the included checkpoint and open the figure. Use `--data-dir PATH` if you moved the dataset.

   ```powershell
   python demo.py --checkpoint runs/discriminator/seed2026/auxiliary/model_12000.pt --truncation 1.0
   Invoke-Item 'runs/demo/five_classes/real_vs_generated.png'
   ```

   To show a single class, run `python demo.py --class-name bicycle --seed 17` and open `runs/demo/bicycle/real_vs_generated.png`. Valid classes are `airplane`, `bicycle`, `boat`, `car`, and `motorbike`. Change `--seed` to draw new samples.

3. Generate 10 samples per mode with the saved checkpoints. The no-auxiliary-head demo shows two real photos and two generated images per class in `runs/demo/no_aux/real_vs_generated.png`. Its individual samples are in `runs/demo/no_aux/generated/`. Random-class AC-GAN and unconditional GAN use standard Gaussian noise, as in the original generation-mode comparison.

   ```powershell
   # No auxiliary head
   python demo.py --checkpoint runs/discriminator/seed2026/image-only/model_12000.pt --truncation 1.0 --output runs/demo/no_aux
   Invoke-Item 'runs/demo/no_aux/real_vs_generated.png'

   # Random-class AC-GAN
   python train.py --checkpoint runs/current/model_12000.pt --random-class --seed 2026 --output runs/demo/random_class

   # Unconditional GAN
   python train.py --checkpoint runs/unconditional/model_12000.pt --output runs/demo/unconditional
   ```

4. Evaluate the earlier CBN-on comparison from the included checkpoints. The separate `1.5` evaluation reproduces the earlier CBN-on truncation setting.

   ```powershell
   python evaluate.py runs/plain_acgan/model_12000.pt runs/current/model_12000.pt --output runs/evaluation
   python evaluate.py runs/current/model_12000.pt --truncation 1.5 --output runs/evaluation_truncated
   ```

5. Export the three-way comparison using both trained checkpoints.

   ```powershell
   python compare_generation.py
   ```

   [Results](results/generation/) include 10 PNGs per mode, a [comparison figure](results/generation/comparison.png), and [metrics.json](results/generation/metrics.json). The four metrics are FID, KID, Inception Score, and balanced class agreement. Class agreement is `null` for the noise-only GAN because it has no target labels. Classifier-predicted category counts are reported for all three modes. The metrics use 512 generated samples per mode, and specified-class generation also has per-class results.

### Evaluate the final model

```bash
python compare_generation.py --conditional runs/discriminator/seed2026/auxiliary/model_12000.pt --truncation 1.0 --output runs/final_report/modes
python evaluate.py runs/plain_acgan/model_12000.pt --truncation 1.0 --output runs/final_report/plain
```

The two AC-GAN generation modes use the final EMA checkpoint and truncated
noise. The separate unconditional GAN uses standard Gaussian noise.

### Evaluate the saved discriminator ablation

From the repository root, evaluate all three saved checkpoints at
truncation 1.0. On Rivanna, prefix the command with
`apptainer exec --nv "$image"` after loading the container.

```bash
python evaluate.py runs/discriminator/seed2026/auxiliary/model_12000.pt runs/discriminator/seed2026/image-only/model_12000.pt runs/discriminator/seed2026/class-conditional/model_12000.pt --truncation 1.0 --output runs/discriminator_eval
```

The evaluator writes `runs/discriminator_eval/scores.csv`, per-model
`metrics.json` files, and a matched-noise comparison figure.
The [original ablation results](results/discriminator/scores.csv) are included.

### Retrain the discriminator ablation (PowerShell)

To retrain the three variants, use a fresh run directory and keep the CBN-off generator, seed,
64×64 crops, 4-pixel translation, 25% horizontal flip, and EMA.
`auxiliary` keeps the AC-GAN classifier. `image-only` removes the auxiliary
head. `class-conditional` gives the image and label to a real/fake discriminator.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$run = 'runs/discriminator_retrain/seed2026'
$variants = @('auxiliary', 'image-only', 'class-conditional')
foreach ($mode in $variants) {
    python train.py --no-cbn --discriminator $mode --framing crop64 --seed 2026 --steps 12000 --horizontal-flip-prob 0.25 --deterministic --output "$run/$mode"
}
$checkpoints = $variants | ForEach-Object { "$run/$_/model_12000.pt" }
python evaluate.py @checkpoints --truncation 1.0 --output "$run/evaluation"
```

Training uses standard Gaussian noise. The command evaluates the new
checkpoints at truncation 1.0 and saves the results in `$run/evaluation`.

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
   apptainer exec "$image" python -m pip install --user --no-deps torch-fidelity==0.4.0
   ```

4. Run the demo in the same shell using the included checkpoint. Open `/standard/mlia/MLIA-ACGAN/code/runs/demo/five_classes/real_vs_generated.png` in the Open OnDemand file browser.

   ```bash
   apptainer exec --nv "$image" python demo.py --checkpoint runs/discriminator/seed2026/auxiliary/model_12000.pt --truncation 1.0
   ```

5. Copy one complete command at a time to generate 10 samples per mode with the saved checkpoints. Open `/standard/mlia/MLIA-ACGAN/code/runs/demo/no_aux/real_vs_generated.png` in the Open OnDemand file browser for the no-auxiliary-head comparison with real photos. The random-class and unconditional commands reproduce the original comparison. Step 6 reproduces the final report metrics.

   ```bash
   # No auxiliary head
   apptainer exec --nv "$image" python demo.py --checkpoint runs/discriminator/seed2026/image-only/model_12000.pt --truncation 1.0 --output runs/demo/no_aux

   # Random-class AC-GAN
   apptainer exec --nv "$image" python train.py --checkpoint runs/current/model_12000.pt --random-class --seed 2026 --output runs/demo/random_class

   # Unconditional GAN
   apptainer exec --nv "$image" python train.py --checkpoint runs/unconditional/model_12000.pt --output runs/demo/unconditional
   ```

6. Reproduce the report's final-model metrics. This writes `metrics.json` with FID, KID, IS, and class hit rate for specified-class, random-class, and noise-only generation. The second command scores the plain AC-GAN and writes `scores.csv`.

   ```bash
   apptainer exec --nv "$image" python compare_generation.py --conditional runs/discriminator/seed2026/auxiliary/model_12000.pt --truncation 1.0 --output runs/final_report/modes
   apptainer exec --nv "$image" python evaluate.py runs/plain_acgan/model_12000.pt --truncation 1.0 --output runs/final_report/plain
   ```

7. Evaluate the final model on your own test set (layout in [DEMO.md](DEMO.md)). The folder must be under `/standard`, `/scratch`, or your home directory so the container can see it. Overall and per-class scores go to `scores.csv`.

   ```bash
   apptainer exec --nv "$image" python evaluate.py runs/discriminator/seed2026/auxiliary/model_12000.pt --test-dir /path/to/test_set --truncation 1.0 --output runs/test_evaluation
   ```

