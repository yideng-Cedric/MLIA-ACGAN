import csv
import hashlib
import itertools
import json
import math
import sys
import zipfile
from pathlib import Path
from statistics import mean, stdev

import torch
from torch import nn

import evaluate as evaluation
import train


root = Path(sys.argv[1])
settings = json.loads((root / "run.json").read_text())
cases = [(32, 32), (32, 8), (32, 16), (32, 64), (32, 128), (16, 64), (64, 16)]
metrics = ["fid", "kid", "is", "class_hit_rate", "within_class_distance"]


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


@torch.no_grad()
def calibrate(generator, noise, labels, batch_size):
    norms = [layer for layer in generator.modules() if isinstance(layer, nn.BatchNorm2d)]
    momenta = [layer.momentum for layer in norms]
    for layer in norms:
        layer.reset_running_stats()
        layer.momentum = None
    generator.train()
    try:
        for z, target in zip(noise.split(batch_size), labels.split(batch_size)):
            generator(z, target)
    finally:
        for layer, momentum in zip(norms, momenta):
            layer.momentum = momentum
        generator.eval()


def run_seed(index):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available(), "A GPU is required."
    device = torch.device("cuda")
    seed = settings["seeds"][index]
    folder = root / f"seed_{seed}"
    folder.mkdir()
    checkpoint = Path("/mnt/base/groups/stretch_bilinear") / f"seed_{seed}/model/model_12000.pt"
    split = train.load_split(Path("/mnt/sysu_shape"))
    counts = torch.bincount(torch.tensor([label for _, label in split["train"]], device=device), minlength=len(split["classes"])).float()
    original_load = evaluation.load_generation_checkpoint
    generator, config, classes, step = original_load(checkpoint, device, weight_key="generator_ema")
    assert step == 12000 and config["seed"] == seed and classes == split["classes"]
    assert config["framing"] == "crop64" and config["conditional_batch_norm"] and config["conditional"]
    assert config["translation_max_px"] == 4 and config["horizontal_flip_prob"] == 0.25
    assert config["batch_size"] == 32 and config["ema_bn_batches"] == 32 and config["ema_decay"] == 0.999
    generator.requires_grad_(False)

    rng = torch.Generator(device=device).manual_seed(3210)
    noise, labels = [], []
    for _ in range(128):
        noise.append(torch.randn(32, 100, 1, 1, device=device, generator=rng))
        labels.append(torch.multinomial(counts, 32, replacement=True, generator=rng))
    noise, labels = torch.cat(noise), torch.cat(labels)
    saved = {name: value.clone() for name, value in generator.named_buffers()}
    with torch.no_grad():
        probe = generator(noise[:32], labels[:32]).clone()
    train.calibrate_batch_norm(generator, counts, 32, 32)
    for name, value in generator.named_buffers():
        torch.testing.assert_close(value, saved[name], rtol=1e-5, atol=1e-6)
    calibrate(generator, noise[:1024], labels[:1024], 32)
    for name, value in generator.named_buffers():
        torch.testing.assert_close(value, saved[name], rtol=1e-5, atol=1e-6)
    with torch.no_grad():
        torch.testing.assert_close(generator(noise[:32], labels[:32]), probe, rtol=1e-4, atol=1e-5)
    print(f"PASS: seed {seed}, saved BN statistics and 32x32 outputs reproduced", flush=True)
    del generator

    for batch_size, batches in cases:
        output = folder / f"bn_{batch_size}x{batches}"
        total = batch_size * batches

        def load_calibrated(path, target_device, *, weight_key=None):
            model, model_config, model_classes, model_step = original_load(path, target_device, weight_key="generator_ema")
            model.requires_grad_(False)
            parameters = {name: value.clone() for name, value in model.named_parameters()}
            calibrate(model, noise[:total], labels[:total], batch_size)
            assert all(torch.equal(value, parameters[name]) for name, value in model.named_parameters())
            assert all(int(layer.num_batches_tracked) == batches for layer in model.modules() if isinstance(layer, nn.BatchNorm2d))
            return model, model_config, model_classes, model_step

        evaluation.load_generation_checkpoint = load_calibrated
        print(f"Evaluating seed {seed}, batch size {batch_size}, {batches} calibration batches", flush=True)
        try:
            evaluation.evaluate([checkpoint], output, Path("/mnt/sysu_shape"), "/mnt/weights/" + Path(settings["host_weights"]).name, 1234, 56017, 1.5)
        finally:
            evaluation.load_generation_checkpoint = original_load

        tags = dict(calibration_batch_size=batch_size, calibration_batches=batches, calibration_inputs=total)
        with (output / "scores.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 6 and all(math.isfinite(float(row[metric])) for row in rows for metric in metrics)
        for row in rows:
            row.update(tags)
        write_csv(output / "scores.csv", rows)
        metadata = dict(**tags, seed=seed, checkpoint=str(checkpoint), calibration_noise="standard_normal", calibration_seed=3210, label_counts=counts.cpu().tolist(), used_label_counts=torch.bincount(labels[:total], minlength=len(classes)).cpu().tolist(), noise_sha256=hashlib.sha256(noise[:total].cpu().numpy().tobytes()).hexdigest(), labels_sha256=hashlib.sha256(labels[:total].cpu().numpy().tobytes()).hexdigest(), parameters_unchanged=True)
        (output / "calibration.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (folder / "PASS.txt").write_text("Seven settings completed; 32x32 baseline reproduced; learnable parameters unchanged.\n")
    print(f"PASS: seed {seed}, all seven settings", flush=True)


def summarize():
    rows = []
    for path in sorted(root.glob("seed_*/bn_*/scores.csv")):
        with path.open(newline="") as file:
            rows.extend(csv.DictReader(file))
    classes = ["overall", "airplane", "bicycle", "boat", "car", "motorbike"]
    expected = set(itertools.product(settings["seeds"], cases, classes))
    keys = [(int(row["seed"]), (int(row["calibration_batch_size"]), int(row["calibration_batches"])), row["category"]) for row in rows]
    complete = len(keys) == len(set(keys)) and set(keys) == expected
    write_csv(root / "scores.csv", rows)
    summary = []
    for (batch_size, batches), category in itertools.product(cases, classes):
        selected = [row for row in rows if int(row["calibration_batch_size"]) == batch_size and int(row["calibration_batches"]) == batches and row["category"] == category]
        if not selected:
            continue
        result = dict(calibration_batch_size=batch_size, calibration_batches=batches, calibration_inputs=batch_size * batches, category=category, n_seeds=len(selected))
        for metric in metrics:
            values = [float(row[metric]) for row in selected]
            result[metric + "_mean"] = mean(values)
            result[metric + "_std"] = stdev(values) if len(values) > 1 else ""
        summary.append(result)
    write_csv(root / "summary.csv", summary)
    status = dict(complete=complete, expected_rows=len(expected), actual_rows=len(rows), missing_conditions=sorted(expected - set(keys)), finished_seeds=len(list(root.glob("seed_*/PASS.txt"))))
    status["complete"] = complete and status["finished_seeds"] == len(settings["seeds"])
    (root / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    archive = root / "bn_results.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as file:
        for path in sorted(root.rglob("*")):
            if path.is_file() and (path.suffix in {".csv", ".json", ".py", ".sh", ".txt", ".log"} or path.name == "comparison.png"):
                file.write(path, path.relative_to(root))
    print(f"Complete: {status['complete']}; rows: {len(rows)}/{len(expected)}", flush=True)
    print(f"Result ZIP: {settings['host_output']}/bn_results.zip", flush=True)
    if not status["complete"]:
        raise SystemExit("INCOMPLETE: inspect task logs and status.json.")


if __name__ == "__main__":
    if sys.argv[2] == "summary":
        summarize()
    else:
        run_seed(int(sys.argv[2]))
