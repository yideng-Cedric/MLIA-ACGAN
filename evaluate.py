"""Measure held-out SYSU-Shape quality, category control, and diversity."""
import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.linalg import svdvals
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch.nn.functional import normalize
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
from torch_fidelity.metric_isc import isc_features_to_metric
from torch_fidelity.metric_kid import kid_features_to_metric

from train import (DATA_DIR, calibrate_batch_norm, crop_annotation, image_tensor, load_generation_checkpoint, load_split,
                   sample, sample_noise, save_samples)
from evaluate_cbn import agreement, features, within_class_distance


N_OVERALL = 512
N_CLASS = 256
NOISE_SEED = 56017
DISCRIMINATOR_NAMES = {
    "conditional_no_cbn": ("acgan", "AC-GAN"),
    "conditional_no_aux": ("no_aux", "No auxiliary head"),
    "cgan": ("cgan", "cGAN"),
}


def frechet_distance(real, fake):
    # The trace of the covariance geometric mean equals the sum of singular values
    # of the cross-product of the centered and scaled feature matrices.
    a, b = real.numpy().astype(np.float64), fake.numpy().astype(np.float64)
    a_mean, b_mean = a.mean(0), b.mean(0)
    a = (a - a_mean) / np.sqrt(len(a) - 1)
    b = (b - b_mean) / np.sqrt(len(b) - 1)
    return float(max(0.0, np.sum((a_mean - b_mean) ** 2) + np.sum(a ** 2) + np.sum(b ** 2)
                     - 2 * svdvals(a @ b.T).sum()))


def metrics(real, fake, logits, kid_subset_size):
    return {
        "n_real": len(real), "n_generated": len(fake),
        "frechet_inception_distance": frechet_distance(real, fake),
        **kid_features_to_metric(fake, real, kid_subset_size=kid_subset_size, kid_subsets=100,
                                 rng_seed=42, verbose=False),
        **isc_features_to_metric(logits, splits=10, rng_seed=42),
    }


def plot_grid(output, label, classes, panels):
    regular = ImageFont.load_default(size=16)
    bold = ImageFont.load_default(size=22)
    tile_height, tile_gap, panel_gap = 112, 8, 22
    margin, row_height = 16, tile_height + 36
    name_width = math.ceil(max(regular.getlength(name) for name in classes))
    first_panel = margin + name_width + panel_gap
    width = margin * 2 + math.ceil(bold.getlength(label))
    layout = []
    for panels_in_row in panels:
        x = first_panel
        row = []
        for heading, images in panels_in_row:
            widths = [round(tile_height * image.shape[-1] / image.shape[-2]) for image in images]
            row.append((x, heading, images, widths))
            images_width = sum(widths) + tile_gap * (len(widths) - 1)
            panel_width = max(images_width, math.ceil(regular.getlength(heading)))
            width = max(width, x + panel_width + margin)
            x += panel_width + panel_gap
        layout.append(row)

    canvas = Image.new("RGB", (width, 50 + row_height * len(layout)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 10), label, fill="#182531", font=bold)
    for index, (name, row) in enumerate(zip(classes, layout)):
        y = 46 + index * row_height
        draw.text((margin, y + 67), name, fill="#182531", font=regular)
        for x, heading, images, widths in row:
            draw.text((x, y), heading, fill="#475561", font=regular)
            for image, width in zip(images, widths):
                tile = Image.fromarray(image.permute(1, 2, 0).numpy())
                tile = tile.resize((width, tile_height), Image.Resampling.LANCZOS)
                canvas.paste(tile, (x, y + 24))
                x += width + tile_gap
    canvas.save(output)


def conditioning_grid(output, name, classes, real, labels, generated, model_name):
    rows = [
        [("Real photo", real[labels == c][:2]),
         (f"{model_name} | fixed noise across classes", generated[c][:6])]
        for c in range(len(classes))
    ]
    plot_grid(output, name, classes, rows)


def noise_grid(output, name, classes, real, labels, generated):
    references = torch.stack([real[labels == c][0] for c in range(len(classes))])
    rows = [[("Real photo", references)],
            [("Ten fixed noise draws, G(z)", generated[:5])],
            [("Noise draws continued", generated[5:10])]]
    plot_grid(output, name, ["Real", "Generated", "Generated"], rows)


def test_rows(test_dir, classes):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    rows = []
    for label, name in enumerate(classes):
        class_dir = test_dir / name
        image_dir = class_dir / "images" if (class_dir / "images").is_dir() else class_dir
        images = [path for path in sorted(image_dir.glob("*"))
                  if path.is_file() and path.suffix.lower() in extensions]
        if len(images) < 2:
            raise ValueError(f"{image_dir} must contain at least two test images")
        rows.extend((path, label) for path in images)
    return rows


def evaluate(checkpoints, output, data_dir, weights_path, overall_noise_seed=1234,
             class_noise_seed=NOISE_SEED, truncation=0.0, *, test_dir=None, compare_ema=False):
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split(data_dir)
    classes = split["classes"]
    train_labels = torch.tensor([label for _, label in split["train"]])
    if compare_ema:
        for checkpoint in checkpoints:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if not saved["config"].get("conditional", True) or not {"generator", "generator_ema"} <= saved.keys():
                raise ValueError("--compare-ema requires conditional checkpoints with raw and EMA generator weights")
        del saved
        class_counts = train_labels.bincount(minlength=len(classes)).float().to(device)
    real_rows = test_rows(test_dir, classes) if test_dir is not None else split["validation"]
    val_labels = torch.tensor([label for _, label in real_rows])
    annotated = [test_dir is None or (path.parent.name == "images" and crop_annotation(path).is_file())
                 for path, _ in real_rows]
    extractor = FeatureExtractorInceptionV3(
        "inception-v3-compat", ["2048", "logits_unbiased"],
        feature_extractor_weights_path=weights_path,
    ).to(device).eval()
    # Use the reference class frequencies for overall conditional metrics.
    label_index = (torch.arange(N_OVERALL) * len(val_labels)) // N_OVERALL
    metric_labels = val_labels[label_index]
    metric_labels = metric_labels[torch.randperm(N_OVERALL, generator=torch.Generator().manual_seed(42))]
    target = torch.arange(len(classes)).repeat_interleave(N_CLASS)
    cached = {}
    score_rows = []
    conditional_samples = {}
    flip_comparisons = defaultdict(dict)
    plain_comparisons = {}
    discriminator_comparisons = defaultdict(dict)
    cbn_comparisons = defaultdict(dict)
    translation_comparisons = defaultdict(dict)
    ema_comparisons = defaultdict(dict)
    weight_keys = ("generator", "generator_ema") if compare_ema else (None,)
    output.mkdir(parents=True, exist_ok=True)

    for checkpoint, weight_key in product(checkpoints, weight_keys):
        generator, config, stored_classes, step = load_generation_checkpoint(checkpoint, device, weight_key=weight_key)
        framing = config.get("framing", "full64")
        conditional = config.get("conditional", True)
        seed = config["seed"]
        flip_prob = config.get("horizontal_flip_prob", 0.0)
        plain_acgan = config.get("plain_acgan", False)
        discriminator_mode = config.get("discriminator_mode", "auxiliary")
        use_cbn = config.get("conditional_batch_norm", False)
        translation = config.get("translation_max_px")
        no_translation = conditional and not plain_acgan and translation == 0
        cbn_off = conditional and config.get("plain_acgan") is False and config.get("conditional_batch_norm") is False
        assert stored_classes == classes
        method = "conditional" if conditional else "unconditional"
        if plain_acgan:
            method = "plain_acgan"
        elif conditional and discriminator_mode == "image-only":
            method = "conditional_no_aux"
        elif conditional and discriminator_mode == "class-conditional":
            method = "cgan"
        elif cbn_off:
            method = "conditional_no_cbn"
        if no_translation and discriminator_mode == "auxiliary":
            method += "_no_translation"
        comparison_method = method
        if compare_ema:
            calibrate_batch_norm(generator, class_counts, config.get("batch_size", 32), config.get("ema_bn_batches", 32))
            method += "_raw" if weight_key == "generator" else "_ema"
        flip_suffix = f"_hflip{flip_prob:g}" if flip_prob else ""
        folder_name = f"{framing}_{method}{flip_suffix}_seed{seed}_step{step}"
        if cbn_off and method in DISCRIMINATOR_NAMES:
            name, _ = DISCRIMINATOR_NAMES[method]
            folder_name = f"{name}_{framing}{flip_suffix}_seed{seed}_step{step}"
        folder = output / folder_name
        folder.mkdir(parents=True, exist_ok=True)
        if framing not in cached:
            train_images = torch.stack([image_tensor(path, framing) for path, _ in split["train"]])
            real = torch.stack([image_tensor(path, framing if has_annotation else "full64")
                                for (path, _), has_annotation in zip(real_rows, annotated)])
            train_features, _ = features(extractor, train_images, device)
            val_features, _ = features(extractor, real, device)
            classifier = LogisticRegression(class_weight="balanced", max_iter=1000)
            classifier.fit(normalize(train_features).numpy(), train_labels.numpy())
            cached[framing] = real, val_features, classifier
        real, val_features, classifier = cached[framing]
        val_pred = classifier.predict(normalize(val_features).numpy())
        latent_limit = truncation if conditional else 0.0
        if conditional:
            metric_images = sample(generator, metric_labels, device, noise_seed=overall_noise_seed,
                                   truncation=latent_limit)
        else:
            metric_images = sample_noise(generator, N_OVERALL, device, noise_seed=overall_noise_seed)
        fake_features, logits = features(extractor, metric_images, device)
        report = dict(framing=framing, conditional=conditional, seed=seed, step=step,
                      method=method, horizontal_flip_prob=flip_prob, truncation=latent_limit,
                      checkpoint=str(checkpoint),
                      overall_noise_seed=overall_noise_seed, class_noise_seed=class_noise_seed,
                      classes=classes, overall=metrics(val_features, fake_features, logits, min(64, len(real))),
                      classifier_on_real=agreement(val_pred, val_labels.numpy(), classes))
        if test_dir is not None:
            report["test_dir"] = str(test_dir)
            cropped = sum(annotated) if framing == "crop64" else 0
            report["reference_preprocessing"] = {"crop64": cropped, "full64": len(real) - cropped}
        if compare_ema:
            report["generator_weights"] = weight_key
            report["batchnorm_calibration"] = dict(batch_size=config.get("batch_size", 32), batches=config.get("ema_bn_batches", 32))
        if conditional:
            fresh_images = sample(generator, target, device, shared_noise=True,
                                  noise_seed=class_noise_seed, truncation=latent_limit)
            fresh_features, fresh_logits = features(extractor, fresh_images, device)
            prediction = classifier.predict(normalize(fresh_features).numpy())
            report["per_class"] = {
                name: metrics(val_features[val_labels == c], fresh_features[target == c],
                              fresh_logits[target == c], min(32, int((val_labels == c).sum())))
                for c, name in enumerate(classes)
            }
            report["classifier_on_generated"] = agreement(prediction, target.numpy(), classes)
            report["class_hit_rate"] = {
                name: float((prediction[target.numpy() == c] == c).mean())
                for c, name in enumerate(classes)
            }
            report["feature_diversity_real"] = within_class_distance(val_features, val_labels, len(classes))
            report["feature_diversity_generated"] = within_class_distance(fresh_features, target, len(classes))
            rows = fresh_images.unflatten(0, (len(classes), N_CLASS))
            _, model_name = DISCRIMINATOR_NAMES.get(method, ("", "AC-GAN"))
            if plain_acgan:
                model_name = "Basic AC-GAN"
            elif no_translation and discriminator_mode == "auxiliary":
                model_name = "AC-GAN without translation"
            if compare_ema:
                model_name = "Raw weights" if weight_key == "generator" else "EMA weights"
            conditioning_grid(folder / "comparison.png", f"{framing} | {model_name} | seed {seed}",
                              classes, real, val_labels, rows, model_name)
            if cbn_off and not compare_ema and method in DISCRIMINATOR_NAMES:
                discriminator_comparisons[seed, step, framing, flip_prob][method] = rows
            if compare_ema:
                ema_comparisons[checkpoint, seed, step, framing, comparison_method][weight_key] = (real, rows)
            elif plain_acgan:
                plain_comparisons[seed, step, framing] = rows
            elif method == "conditional":
                flip_comparisons[seed, step, framing][flip_prob] = (real, rows)
                conditional_samples[seed, step, framing] = rows
            if not compare_ema and conditional and not plain_acgan and discriminator_mode == "auxiliary":
                key = (seed, step, framing, flip_prob, config.get("batch_size"), config.get("adam_lr"), config.get("ema_decay"))
                cbn_comparisons[key + (translation,)][use_cbn] = (real, rows)
                translation_comparisons[key + (use_cbn,)][translation] = (real, rows)
        else:
            prediction = classifier.predict(normalize(fake_features).numpy())
            report["predicted_class_counts"] = dict(zip(
                classes, np.bincount(prediction, minlength=len(classes)).tolist()
            ))
            noise_draws = sample_noise(generator, 10, device, noise_seed=NOISE_SEED)
            noise_grid(folder / "comparison.png", f"{framing} | Unconditional GAN | seed {seed}",
                       classes, real, val_labels, noise_draws)
            if (seed, step, framing) in conditional_samples:
                conditioned = conditional_samples[seed, step, framing]
                panels = [
                    [("Real photo", real[val_labels == c][:1]),
                     ("Conditional | two fixed noise draws", conditioned[c][:2])]
                    for c in range(len(classes))
                ]
                panels += [[("Unconditional | five noise draws", noise_draws[:5])],
                           [("Unconditional | five more noise draws", noise_draws[5:])]]
                plot_grid(output / f"conditional_vs_unconditional_seed{seed}_step{step}.png",
                          f"SYSU-Shape | {framing} | Seed {seed}",
                          [*classes, "Generated", "Generated"], panels)
        diversity = report.get("feature_diversity_generated", [])
        class_diversity = dict(zip(classes, diversity))
        if diversity:
            class_diversity["overall"] = float(np.mean(diversity))
        for category, quality in {"overall": report["overall"], **report.get("per_class", {})}.items():
            score_rows.append({
                "framing": framing, "conditional": conditional, "seed": seed, "step": step,
                "method": method, "horizontal_flip_prob": flip_prob, "truncation": latent_limit,
                "category": category,
                "n_real": quality["n_real"], "n_generated": quality["n_generated"],
                "fid": quality["frechet_inception_distance"],
                "kid": quality["kernel_inception_distance_mean"], "is": quality["inception_score_mean"],
                "within_class_distance": class_diversity.get(category),
                "class_hit_rate": report.get("class_hit_rate", {}).get(
                    category, report.get("classifier_on_generated", {}).get("balanced_accuracy")
                    if category == "overall" else None
                ),
            })
        save_samples(generator, conditional, classes, device, folder / "final_samples",
                     truncation=latent_limit)
        (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"{folder.name}: {report['overall']}", flush=True)

    with (output / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(score_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(score_rows)

    for (seed, step, framing), variants in flip_comparisons.items():
        if 0.0 not in variants or len(variants) != 2:
            continue
        real, baseline = variants[0.0]
        (probability,) = variants.keys() - {0.0}
        _, flipped = variants[probability]
        panels = [
            [("Real photo", real[val_labels == c][:1]),
             ("Translation baseline", baseline[c][:4]),
             (f"Translation + horizontal flip ({probability:.0%})", flipped[c][:4])]
            for c in range(len(classes))
        ]
        plot_grid(output / f"horizontal_flip_seed{seed}_step{step}.png",
                  f"{framing} | Matched noise | Seed {seed} | {step:,} updates", classes, panels)


    for (seed, step, framing, flip_prob, _, _, _, translation), variants in cbn_comparisons.items():
        if variants.keys() != {False, True}:
            continue
        real, cbn_off_rows = variants[False]
        _, cbn_on_rows = variants[True]
        panels = [[("Real validation", real[val_labels == c][:1]), ("CBN off", cbn_off_rows[c][:4]), ("CBN on", cbn_on_rows[c][:4])] for c in range(len(classes))]
        plot_grid(output / f"cbn_ablation_{framing}_translation{translation}_hflip{flip_prob:g}_seed{seed}_step{step}.png", f"{framing} | Matched noise | Seed {seed} | {step:,} updates", classes, panels)

    for (seed, step, framing, flip_prob, _, _, _, use_cbn), variants in translation_comparisons.items():
        if not {0, 4} <= variants.keys():
            continue
        real, translation_off = variants[0]
        _, translation_on = variants[4]
        panels = [[("Real validation", real[val_labels == c][:1]), ("Translation off (0px)", translation_off[c][:4]), ("Translation on (4px)", translation_on[c][:4])] for c in range(len(classes))]
        plot_grid(output / f"translation_ablation_{framing}_cbn{int(use_cbn)}_hflip{flip_prob:g}_seed{seed}_step{step}.png", f"{framing} | Matched noise | Seed {seed} | {step:,} updates", classes, panels)

    for (_, seed, step, framing, method), variants in ema_comparisons.items():
        real, raw = variants["generator"]
        _, ema = variants["generator_ema"]
        panels = [[("Real validation", real[val_labels == c][:1]), ("Raw weights", raw[c][:4]), ("EMA weights", ema[c][:4])] for c in range(len(classes))]
        plot_grid(output / f"ema_ablation_{framing}_{method}_seed{seed}_step{step}.png", f"{framing} | Matched noise | Seed {seed} | {step:,} updates", classes, panels)

    for key, basic_rows in plain_comparisons.items():
        seed, step, framing = key
        for probability, (real, current_rows) in flip_comparisons[key].items():
            if not probability:
                continue
            panels = [
                [("Real photo", real[val_labels == c][:1]),
                 ("Basic AC-GAN", basic_rows[c][:4]),
                 (f"AC-GAN + translation + CBN + EMA + flip ({probability:.0%})", current_rows[c][:4])]
                for c in range(len(classes))
            ]
            plot_grid(output / f"basic_vs_current_seed{seed}_step{step}.png",
                      f"{framing} | Matched noise | Seed {seed} | {step:,} updates", classes, panels)


    for (seed, step, framing, flip_prob), variants in discriminator_comparisons.items():
        if not DISCRIMINATOR_NAMES.keys() <= variants.keys():
            continue
        real, _, _ = cached[framing]
        panels = [
            [("Real photo", real[val_labels == c][:1])]
            + [(name, variants[method][c][:2])
               for method, (_, name) in DISCRIMINATOR_NAMES.items()]
            for c in range(len(classes))
        ]
        suffix = f"_hflip{flip_prob:g}" if flip_prob else ""
        plot_grid(output / f"comparison_{framing}{suffix}_seed{seed}_step{step}.png",
                  f"Matched noise | CBN off | Truncation {truncation:g} | Seed {seed}", classes, panels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="SYSU-Shape root for the fixed split")
    parser.add_argument("--test-dir", type=Path, help="External test set with SYSU-Shape or flat class folders")
    parser.add_argument("--inception-weights", type=Path)
    parser.add_argument("--compare-ema", action="store_true", help="Compare raw and EMA generator weights with matching BatchNorm recalibration")
    parser.add_argument("--overall-noise-seed", type=int, default=1234)
    parser.add_argument("--class-noise-seed", type=int, default=NOISE_SEED)
    parser.add_argument("--truncation", type=float, default=0.0,
                        help="Latent limit for conditional checkpoints; 0 uses standard Gaussian noise")
    args = parser.parse_args()
    if not math.isfinite(args.truncation) or args.truncation < 0:
        parser.error("--truncation must be finite and nonnegative")
    with threadpool_limits(limits=4):
        evaluate(args.checkpoints, args.output, args.data_dir, args.inception_weights,
                 args.overall_noise_seed, args.class_noise_seed, args.truncation, test_dir=args.test_dir, compare_ema=args.compare_ema)


if __name__ == "__main__":
    main()

