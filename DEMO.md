# Test and generate with pretrained models

Run these commands from the repository root with the dependencies in
[README.md](README.md#run-the-project). The repository includes the final
checkpoints in `runs/`. Load them directly for inference.

| Model | Checkpoint |
| --- | --- |
| Final AC-GAN (CBN off, auxiliary head and EMA) | `runs/discriminator/seed2026/auxiliary/model_12000.pt` |
| AC-GAN with no auxiliary head | `runs/discriminator/seed2026/image-only/model_12000.pt` |
| Standard cGAN | `runs/discriminator/seed2026/class-conditional/model_12000.pt` |
| Earlier improved AC-GAN (CBN on) | `runs/current/model_12000.pt` |
| Plain AC-GAN | `runs/plain_acgan/model_12000.pt` |
| Unconditional GAN | `runs/unconditional/model_12000.pt` |

## Live demo

The demo defaults to the final AC-GAN and truncation at 1.0. It puts two
real SYSU-Shape photos next to two new images per class.

```powershell
python demo.py --checkpoint runs/discriminator/seed2026/auxiliary/model_12000.pt --truncation 1.0
Invoke-Item 'runs/demo/five_classes/real_vs_generated.png'
```

Use `--class-name bicycle` for one class or `--seed 17` to change the
sampled noise. Individual PNGs are in the output's `generated/` folder.

## Generate without reference photos

This command needs only the checkpoint. It generates two images for
`bicycle`. Omit `--class-name` to generate two images for each of the five
classes.

```bash
python train.py --checkpoint runs/discriminator/seed2026/auxiliary/model_12000.pt --class-name bicycle --truncation 1.0 --output runs/test_samples
```

## Evaluate on your own test set

Use the same layout as the original SYSU-Shape dataset. Each class can
have an `images/` folder and an `annotations/` folder with matching `.mat`
files. Provide at least two images per class.

```text
test_set/
  airplane/
    images/
      example.jpg
    annotations/
      example.mat
  bicycle/
    images/
    annotations/
  boat/
    images/
    annotations/
  car/
    images/
    annotations/
  motorbike/
    images/
    annotations/
```

```bash
python evaluate.py runs/discriminator/seed2026/auxiliary/model_12000.pt --test-dir "/path/to/test_set" --truncation 1.0 --output runs/test_evaluation
```

The evaluator uses these photos as the real reference for FID and KID and
writes overall and per-class metrics to `scores.csv`, with details in
`metrics.json`. It fits the independent class-agreement probe on the
bundled SYSU-Shape training split. The final AC-GAN uses the same object
crop and 64×64 resize as the report when a matching `.mat` file is present.
For photos without annotations, the evaluator resizes the full photo. You
can also put photos directly inside each class folder. The report records
how many reference images were cropped or resized as full photos.

Omit `--test-dir` to evaluate the bundled validation split. Use
`--data-dir` to point to a relocated copy of the bundled SYSU-Shape dataset.
The evaluator downloads Inception weights on first use. For offline
evaluation, use `--inception-weights PATH` with an existing copy.

## Rivanna

Clone or pull the latest `main` to get the weights. Follow the
[Rivanna setup](README.md#rivanna-bash) to load the container. Run the
commands above with `apptainer exec --nv "$image"` before `python`. Test
paths must be visible from the container. Open the demo PNG in the
Open OnDemand file browser.
