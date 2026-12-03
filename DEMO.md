# Live demo

Use the CBN-off AC-GAN with the auxiliary classifier and EMA weights
(training seed 2026, 12,000 updates). The demo uses truncation at 1.0
and shows two real photos and two generated images for each of the five
classes. This model had the lowest FID and KID and the highest class hit
rate in the [discriminator comparison](results/discriminator/scores.csv).

## Local (Windows PowerShell)

From the repository root, pull the latest `main` and use the included checkpoint.

```powershell
git pull --ff-only
python demo.py --checkpoint runs/discriminator/seed2026/auxiliary/model_12000.pt --truncation 1.0
Invoke-Item 'runs/demo/five_classes/real_vs_generated.png'
```

## Rivanna (Bash)

Clone the repository or pull the latest `main` into the existing Rivanna copy.
Git includes the same checkpoint used locally. Open the
[GPU job shell and load the PyTorch container](README.md#rivanna-bash).

```bash
apptainer exec --nv "$image" python demo.py \
  --checkpoint runs/discriminator/seed2026/auxiliary/model_12000.pt --truncation 1.0
```

Open `runs/demo/five_classes/real_vs_generated.png` in the Open OnDemand
file browser. Individual 64×64 samples are in the adjacent `generated/`
folder. Add `--class-name bicycle` to show one class, or change `--seed`
to sample different images.
