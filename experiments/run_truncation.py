import csv
import json
import sys
import zipfile
from pathlib import Path
from statistics import mean, stdev

import torch
from threadpoolctl import threadpool_limits

from evaluate import evaluate

output = Path(sys.argv[1])
settings = json.loads((output / "run.json").read_text())
checkpoints = [Path(path) for path in settings["checkpoints"]]
assert torch.cuda.is_available(), "The evaluation job requires a GPU."

for path in checkpoints:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    assert checkpoint["step"] == 12000 and "generator_ema" in checkpoint
    assert config["framing"] == "crop64" and not config["conditional_batch_norm"]
    assert config["translation_max_px"] == 4 and config["horizontal_flip_prob"] == 0.25

with threadpool_limits(limits=4):
    for limit in settings["thresholds"]:
        print(f"\nEvaluating truncation {limit:g}", flush=True)
        evaluate(checkpoints, output / f"trunc_{limit:g}", Path(settings["data_dir"]), Path(settings["weights"]), settings["overall_noise_seed"], settings["class_noise_seed"], limit)

rows = []
for limit in settings["thresholds"]:
    with (output / f"trunc_{limit:g}" / "scores.csv").open(newline="") as file:
        current = list(csv.DictReader(file))
    assert len(current) == 18, f"Unexpected score count for truncation {limit:g}"
    assert all(float(row["truncation"]) == limit for row in current)
    rows.extend(current)

with (output / "scores.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

summary = []
categories = ["overall", "airplane", "bicycle", "boat", "car", "motorbike"]
for limit in settings["thresholds"]:
    for category in categories:
        selected = [row for row in rows if float(row["truncation"]) == limit and row["category"] == category]
        assert len(selected) == 3 and {int(row["seed"]) for row in selected} == {42, 123, 2026}
        result = dict(truncation=limit, category=category, n_seeds=3)
        for metric in ["class_hit_rate", "fid", "kid", "is", "within_class_distance"]:
            values = [float(row[metric]) for row in selected]
            result[f"{metric}_mean"] = mean(values)
            result[f"{metric}_std"] = stdev(values)
        summary.append(result)

with (output / "summary.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(summary[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)

archive = output / "truncation_results.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as file:
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.suffix in {".csv", ".json", ".png", ".py", ".sh", ".txt"}:
            file.write(path, path.relative_to(output))

print(f"\nPASS: {archive}", flush=True)
