# Component ablations and sampling studies

These experiments were run by Youngwoong Kim. He added independent CBN and translation controls, extended raw/EMA evaluation, and ran the component, interpolation, truncation, and BatchNorm recalibration studies below. The results use seeds 42, 123, and 2026. Each `summary.csv` contains the mean and sample standard deviation across the three seeds, including per-class scores.

The sweeps use separate runs from the single-seed main comparison. Training uses standard Gaussian noise. Truncation changes sampling after training.

## Component ablations

Each pair uses 12,000-update checkpoints, matched evaluation noise, and the same settings except for the component being compared. Horizontal flips stay at 25%. Both CBN settings retain the class label input to the generator. Raw and EMA weights come from the same checkpoints and use the same BatchNorm recalibration procedure.

| Comparison | Mean FID | Mean class hit rate |
| --- | --- | --- |
| CBN on to off | 156.74 to 154.52 | 74.38% to 76.51% |
| Translation 0 to 4 pixels | 201.82 to 156.74 | 46.09% to 74.38% |
| Raw to EMA weights | 169.91 to 156.74 | 69.61% to 74.48% |

Turning CBN off raised car hit rate from 58.20% to 62.37% and lowered bicycle hit rate from 64.58% to 63.80%. Translation and EMA improved overall FID and hit rate in these paired comparisons.

Scores and summaries are in [`cbn_ablation`](../results/cbn_ablation/), [`translation_ablation`](../results/translation_ablation/), and [`ema_ablation`](../results/ema_ablation/).

From the repository root, repeat the following commands with `seed` set to 42, 123, and 2026. Use a fresh output directory for each run. Add `--data-dir PATH` if the dataset is elsewhere. On CUDA, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python.

```bash
seed=42
python train.py --framing crop64 --seed "$seed" --steps 12000 --horizontal-flip-prob 0.25 --deterministic --output "runs/components/seed_$seed/cbn_on"
python train.py --framing crop64 --seed "$seed" --steps 12000 --horizontal-flip-prob 0.25 --deterministic --no-cbn --output "runs/components/seed_$seed/cbn_off"
python train.py --framing crop64 --seed "$seed" --steps 12000 --horizontal-flip-prob 0.25 --deterministic --no-translation --output "runs/components/seed_$seed/translation_off"

python evaluate.py "runs/components/seed_$seed/cbn_on/model_12000.pt" "runs/components/seed_$seed/cbn_off/model_12000.pt" --output "runs/components/seed_$seed/cbn_evaluation"
python evaluate.py "runs/components/seed_$seed/cbn_on/model_12000.pt" "runs/components/seed_$seed/translation_off/model_12000.pt" --output "runs/components/seed_$seed/translation_evaluation"
python evaluate.py "runs/components/seed_$seed/cbn_on/model_12000.pt" --compare-ema --output "runs/components/seed_$seed/ema_evaluation"
```

The evaluator writes overall and per-class CSV scores, metrics JSON files, and matched-noise comparison grids. `--compare-ema` recalibrates BatchNorm separately for raw and EMA weights using the same noise and label draws. It also supports the conditional GAN discriminator variants in `main` and the existing `--test-dir` option.

## Truncation sweep

The fixed checkpoints use standard BatchNorm, four-pixel translation, 25% horizontal flips, and EMA. Each threshold is evaluated with the same noise seeds and validation reference.

| Sampling threshold | Mean FID | Mean class hit rate | Mean within-class feature distance |
| --- | --- | --- | --- |
| Untruncated | 154.52 | 76.51% | 0.3183 |
| 0.5 | 132.76 | 95.13% | 0.1980 |
| 1.0 | 123.61 | 92.92% | 0.2612 |
| 1.5 | 134.13 | 86.25% | 0.2927 |
| 2.0 | 144.98 | 81.30% | 0.3079 |

Threshold 1.0 gave the lowest FID and KID among these settings. Threshold 0.5 gave the highest class hit rate. The lower within-class cosine distance indicates less variation in the measured Inception features. This distance is a proxy for variation in the selected features.

The full results are in [`truncation_sweep`](../results/truncation_sweep/).

## Resize interpolation

We trained six combinations of direct resizing or aspect-ratio-preserving padding with bilinear, bicubic, or Lanczos interpolation. All use CBN, translation, horizontal flips, and EMA. There are 18 training runs across three seeds, with checkpoints at 12,000 and 24,000 updates. Evaluation uses both a common direct-resize bilinear reference and a common padded bilinear reference, with standard noise and truncation at 1.5.

For direct resizing at 12,000 updates, truncation at 1.5, and the common direct-resize bilinear reference, the results are as follows.

| Training interpolation | Mean FID | Bicycle hit rate | Car hit rate |
| --- | --- | --- | --- |
| Bilinear | 145.03 | 75.13% | 66.93% |
| Bicubic | 137.98 | 79.95% | 72.92% |
| Lanczos | 134.55 | 82.42% | 74.48% |

These results test whether preprocessing affects the weak classes. The thin-structure explanation remains a hypothesis. Main training and demo preprocessing use bilinear interpolation.

The full results are in [`resize_interpolation`](../results/resize_interpolation/).

## BatchNorm recalibration

We evaluated seven schedules on fixed CBN-on EMA checkpoints from the direct-resize bilinear runs at 12,000 updates. Sampling uses truncation at 1.5. Calibration uses standard Gaussian noise with seed 3210 and labels sampled from the training class frequencies. The runner verifies that learnable parameters stay unchanged and reproduces the saved default BatchNorm statistics before evaluating the alternatives.

| Calibration batch size | Batches | Inputs | Mean FID | Mean class hit rate |
| --- | --- | --- | --- | --- |
| 32 | 32 | 1024 | 145.03 | 82.55% |
| 32 | 8 | 256 | 146.17 | 82.73% |
| 32 | 16 | 512 | 145.67 | 82.71% |
| 32 | 64 | 2048 | 145.40 | 82.71% |
| 32 | 128 | 4096 | 145.40 | 82.89% |
| 16 | 64 | 1024 | 144.70 | 82.63% |
| 64 | 16 | 1024 | 145.31 | 82.79% |

The lowest mean FID and highest class hit rate came from different schedules. The changes were small in this comparison. The default in the main training code is 32 batches of 32 samples.

The full results are in [`batchnorm_recalibration`](../results/batchnorm_recalibration/).

## Reproduce the sweeps on Rivanna

The runners retain the container paths used by the experiments. Run the commands from the repository root. Set the following host paths to your dataset, Inception weights, run directory, and container. Load the course PyTorch 2.9.0 container as described in the main README.

```bash
data_dir=/path/to/sysu-shape-dataset
weights=/path/to/inception.pth
image="$CONTAINERDIR/pytorch-2.9.0.sif"
export APPTAINERENV_PYTHONPATH=/mnt/code
export APPTAINERENV_CUBLAS_WORKSPACE_CONFIG=:4096:8
```

For resizing, copy the settings into a fresh run directory. Run the smoke check first. Training indices 0 through 17 select the six groups and three seeds in `resize.json`.

```bash
resize_dir=/path/to/resize_run
mkdir -p "$resize_dir"
cp experiments/resize.json "$resize_dir/run.json"
apptainer exec --nv --bind "$PWD:/mnt/code,$data_dir:/mnt/sysu_shape,$weights:/mnt/weights/inception.pth,$resize_dir:/mnt/output" "$image" python -m experiments.run_resize /mnt/output smoke
for index in {0..17}; do
    apptainer exec --nv --bind "$PWD:/mnt/code,$data_dir:/mnt/sysu_shape,$weights:/mnt/weights/inception.pth,$resize_dir:/mnt/output" "$image" python -m experiments.run_resize /mnt/output train "$index"
done
apptainer exec --nv --bind "$PWD:/mnt/code,$data_dir:/mnt/sysu_shape,$weights:/mnt/weights/inception.pth,$resize_dir:/mnt/output" "$image" python -m experiments.run_resize /mnt/output summary
```

For BatchNorm recalibration, `resize_dir` must contain the completed direct-resize bilinear checkpoints. Indices 0, 1, and 2 select seeds 42, 123, and 2026.

```bash
bn_dir=/path/to/bn_run
mkdir -p "$bn_dir"
cp experiments/bn.json "$bn_dir/run.json"
for index in {0..2}; do
    apptainer exec --nv --bind "$PWD:/mnt/code,$data_dir:/mnt/sysu_shape,$weights:/mnt/weights/inception.pth,$resize_dir:/mnt/base,$bn_dir:/mnt/output" "$image" python -m experiments.run_bn /mnt/output "$index"
done
apptainer exec --nv --bind "$PWD:/mnt/code,$bn_dir:/mnt/output" "$image" python -m experiments.run_bn /mnt/output summary
```

For truncation, `cbn_dir` must contain `seed_42/cbn_off/model_12000.pt`, `seed_123/cbn_off/model_12000.pt`, and `seed_2026/cbn_off/model_12000.pt`. The runner evaluates all five thresholds in a fresh directory.

```bash
cbn_dir=/path/to/cbn_ablation
truncation_dir=/path/to/truncation_run
mkdir -p "$truncation_dir"
cp experiments/truncation.json "$truncation_dir/run.json"
apptainer exec --nv --bind "$PWD:/mnt/code,$data_dir:/mnt/sysu_shape,$weights:/mnt/weights/inception.pth,$cbn_dir:/mnt/cbn,$truncation_dir:/mnt/output" "$image" python -m experiments.run_truncation /mnt/output
```

The resize and BatchNorm summary commands check the expected condition counts. Saved CSVs include the original per-run scores and three-seed summaries. `settings.json` in each result directory records the archived run settings and source hashes. Report-ready text is in [`report_additions.tex`](report_additions.tex).
