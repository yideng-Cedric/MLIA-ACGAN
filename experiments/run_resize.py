import csv
import itertools
import json
import math
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

import evaluate as evaluation
import train

root = Path(sys.argv[1])
settings = json.loads((root / "run.json").read_text())
split = train.load_split(Path("/mnt/sysu_shape"))
classes = split["classes"]
groups = settings["groups"]
seeds = settings["seeds"]
weights = Path("/mnt/weights") / Path(settings["host_weights"]).name
original_image_tensor = train.image_tensor


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prepare_image(path, framing, resize_mode, resample):
    with Image.open(path) as source:
        image = source.convert("RGB")
    if framing == "crop64":
        image = image.crop(train.crop_box(path, *image.size))
    method = getattr(Image.Resampling, resample.upper())
    if resize_mode == "pad":
        image = ImageOps.pad(image, (64, 64), method=method, color=(0, 0, 0))
    else:
        image = image.resize((64, 64), resample=method)
    return torch.from_numpy(np.array(image)).permute(2, 0, 1)


def train_model(folder, group, seed, steps):
    resize_mode, resample = group.split("_")
    folder.parent.mkdir(parents=True, exist_ok=True)
    experiment = dict(group=group, resize_mode=resize_mode, resample=resample, seed=seed, steps=steps, conditional_batch_norm=True, translation_max_px=4, horizontal_flip_prob=0.25, pad_color=[0, 0, 0])
    (folder.parent / "experiment.json").write_text(json.dumps(experiment, indent=2) + "\n")
    train.image_tensor = lambda path, framing: prepare_image(path, framing, resize_mode, resample)

    print(f"Training {group}, seed {seed}, {steps} updates", flush=True)
    train.train(split, "crop64", True, seed, steps, torch.device("cuda"), folder, horizontal_flip_prob=0.25, no_cbn=False, no_translation=False)

    with (folder / "training.csv").open(newline="") as file:
        losses = list(csv.DictReader(file))
    assert len(losses) == steps
    assert all(math.isfinite(float(row[key])) for row in losses for key in ["d_loss", "g_loss"]), "Non-finite training loss."

    checkpoint = torch.load(folder / f"model_{steps}.pt", map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    assert checkpoint["step"] == steps and checkpoint["classes"] == classes
    assert config["conditional"] and config["conditional_batch_norm"]
    assert config["translation_max_px"] == 4 and config["horizontal_flip_prob"] == 0.25
    assert config["batch_size"] == 32 and config["deterministic"]
    assert "generator_ema" in checkpoint


def evaluate_models(checkpoints, output, group, reference, truncation):
    resize_mode, resample = group.split("_")
    evaluation.image_tensor = lambda path, framing: prepare_image(path, framing, reference, "bilinear")
    print(f"Evaluating {group}, reference {reference}, truncation {truncation:g}", flush=True)

    with threadpool_limits(limits=4):
        evaluation.evaluate(checkpoints, output, Path("/mnt/sysu_shape"), str(weights), settings["overall_noise_seed"], settings["class_noise_seed"], truncation)

    tags = dict(group=group, resize_mode=resize_mode, resample=resample, reference_resize_mode=reference, reference_resample="bilinear")
    with (output / "scores.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row.update(tags)
    write_csv(output / "scores.csv", rows)

    for path in output.glob("*/metrics.json"):
        report = json.loads(path.read_text())
        report.update(tags)
        path.write_text(json.dumps(report, indent=2) + "\n")


def smoke_test():
    for path, label in split["train"] + split["validation"]:
        annotation = path.parent.parent / "annotations" / (path.stem + ".mat")
        assert path.is_file() and annotation.is_file(), f"Missing dataset file: {path}"

    examples = [next(path for path, target in split["train"] if target == label) for label in range(len(classes))]
    for path in examples:
        baseline = original_image_tensor(path, "crop64")
        for group in groups:
            resize_mode, resample = group.split("_")
            image = prepare_image(path, "crop64", resize_mode, resample)
            assert image.shape == (3, 64, 64) and image.dtype == torch.uint8
            if group == "stretch_bilinear":
                assert torch.equal(image, baseline), f"Baseline mismatch: {path}"

    for group in groups:
        train_model(root / "smoke" / group / "model", group, 42, 1)

    checkpoint = root / "smoke" / "stretch_bilinear" / "model" / "model_1.pt"
    for reference in settings["references"]:
        evaluate_models([checkpoint], root / "smoke" / ("evaluation_" + reference), "stretch_bilinear", reference, 0)

    (root / "smoke" / "PASS.txt").write_text("All six preprocessing groups and both evaluation references passed.\n")
    print("PASS: smoke test", flush=True)


def run_training(index):
    group = groups[index // len(seeds)]
    seed = seeds[index % len(seeds)]
    folder = root / "groups" / group / f"seed_{seed}"
    train_model(folder / "model", group, seed, settings["steps"])
    checkpoints = [folder / "model" / f"model_{step}.pt" for step in settings["checkpoints"]]
    assert all(path.is_file() for path in checkpoints)

    for reference in settings["references"]:
        for truncation in settings["truncations"]:
            output = folder / "evaluation" / f"{reference}_t{truncation:g}"
            evaluate_models(checkpoints, output, group, reference, truncation)

    (folder / "PASS.txt").write_text("Training and evaluation completed.\n")
    print(f"PASS: {group}, seed {seed}", flush=True)


def summarize():
    rows = []
    for path in sorted(root.glob("groups/*/seed_*/evaluation/*/scores.csv")):
        with path.open(newline="") as file:
            rows.extend(csv.DictReader(file))

    categories = ["overall"] + classes
    expected = set(itertools.product(groups, seeds, settings["checkpoints"], settings["references"], settings["truncations"], categories))
    actual = [(row["group"], int(row["seed"]), int(row["step"]), row["reference_resize_mode"], float(row["truncation"]), row["category"]) for row in rows]
    complete = len(actual) == len(set(actual)) and set(actual) == expected
    write_csv(root / "scores.csv", rows)

    collected = defaultdict(list)
    for row in rows:
        key = (row["group"], int(row["step"]), row["reference_resize_mode"], float(row["truncation"]), row["category"])
        collected[key].append(row)

    summary = []
    for (group, step, reference, truncation, category), selected in sorted(collected.items()):
        resize_mode, resample = group.split("_")
        result = dict(group=group, resize_mode=resize_mode, resample=resample, step=step, reference_resize_mode=reference, reference_resample="bilinear", truncation=truncation, category=category, n_seeds=len(selected))
        for metric in ["class_hit_rate", "fid", "kid", "is", "within_class_distance"]:
            values = [float(row[metric]) for row in selected]
            result[metric + "_mean"] = mean(values)
            result[metric + "_std"] = stdev(values) if len(values) > 1 else ""
        summary.append(result)
    write_csv(root / "summary.csv", summary)

    status = dict(complete=complete, expected_rows=len(expected), actual_rows=len(rows), missing_conditions=sorted(expected - set(actual)))
    status["finished_training_tasks"] = len(list(root.glob("groups/*/seed_*/PASS.txt")))
    (root / "status.json").write_text(json.dumps(status, indent=2) + "\n")

    archive = root / "resize_results.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as file:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix in {".csv", ".json", ".py", ".sh", ".txt", ".log"} or path.name == "comparison.png":
                file.write(path, path.relative_to(root))

    print(f"Complete: {complete}; score rows: {len(rows)}/{len(expected)}", flush=True)
    print(f"Result ZIP: {settings['host_output']}/resize_results.zip", flush=True)
    if not complete:
        raise SystemExit("INCOMPLETE: inspect status.json and task logs.")
    print("PASS: all 18 training tasks and all evaluations completed.", flush=True)


action = sys.argv[2]
if action == "summary":
    summarize()
else:
    assert torch.cuda.is_available(), "A GPU is required."
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    if action == "smoke":
        smoke_test()
    elif action == "train":
        run_training(int(sys.argv[3]))
    else:
        raise SystemExit("Unknown action: " + action)
