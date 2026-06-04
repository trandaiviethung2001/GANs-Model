from argparse import ArgumentParser
from csv import DictReader, DictWriter
from html import escape
from math import exp
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def first_existing(paths):
    for path in paths:
        if Path(path).exists():
            return path
    return paths[0]


def infer_generator_profile(checkpoint_path):
    name = Path(checkpoint_path).name.lower()
    if "improved" in name or "ema" in name:
        return "improved"
    return "legacy"


def read_metric_rows(csv_path):
    with Path(csv_path).open(newline="") as csv_file:
        rows = list(DictReader(csv_file))

    parsed = []
    for row in rows:
        parsed_row = {}
        for key, value in row.items():
            if value == "":
                parsed_row[key] = None
                continue
            try:
                parsed_row[key] = float(value)
            except (TypeError, ValueError):
                parsed_row[key] = value
        parsed.append(parsed_row)
    return parsed


def write_svg(path, width, height, body):
    content = "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        "<defs>",
        "<style>",
        ".bg{fill:#f8fafc}.card{fill:#fff;stroke:#cbd5e1;stroke-width:1.2;rx:8}",
        ".title{font:700 28px Segoe UI,Arial,sans-serif;fill:#0f172a}",
        ".subtitle{font:400 14px Segoe UI,Arial,sans-serif;fill:#475569}",
        ".chart-title{font:700 18px Segoe UI,Arial,sans-serif;fill:#0f172a}",
        ".axis{stroke:#94a3b8;stroke-width:1}.grid{stroke:#e2e8f0;stroke-width:1}",
        ".tick{font:400 11px Segoe UI,Arial,sans-serif;fill:#64748b}",
        ".legend{font:600 12px Segoe UI,Arial,sans-serif;fill:#334155}",
        ".note{font:400 12px Segoe UI,Arial,sans-serif;fill:#64748b}",
        ".bar-label{font:600 12px Segoe UI,Arial,sans-serif;fill:#334155}",
        "</style>",
        "</defs>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}"/>',
        body,
        "</svg>",
    ])
    Path(path).write_text(content, encoding="utf-8")


def fmt_tick(value):
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    if abs(value) >= 1:
        return f"{value:.2f}"
    return f"{value:.4f}"


def nice_bounds(values, ymin=None, ymax=None):
    values = [float(value) for value in values if value is not None]
    if not values:
        return 0.0, 1.0

    low = min(values) if ymin is None else ymin
    high = max(values) if ymax is None else ymax
    if low == high:
        pad = max(abs(low) * 0.1, 1.0)
        return low - pad, high + pad

    pad = (high - low) * 0.08
    low = low - pad if ymin is None else ymin
    high = high + pad if ymax is None else ymax
    return low, high


def line_chart_group(title, rows, x_key, series, x, y, width, height, y_bounds=None):
    plot_left = x + 62
    plot_top = y + 52
    plot_width = width - 92
    plot_height = height - 92
    plot_bottom = plot_top + plot_height
    plot_right = plot_left + plot_width

    x_values = [float(row[x_key]) for row in rows if x_key in row]
    y_values = []
    for row in rows:
        for key, _label, _color in series:
            value = row.get(key)
            if isinstance(value, (int, float)):
                y_values.append(value)

    if not x_values or not y_values:
        return ""

    x_min, x_max = min(x_values), max(x_values)
    if x_min == x_max:
        x_min -= 1
        x_max += 1
    y_min, y_max = nice_bounds(y_values, *(y_bounds or (None, None)))

    def sx(value):
        return plot_left + (float(value) - x_min) / (x_max - x_min) * plot_width

    def sy(value):
        return plot_bottom - (float(value) - y_min) / (y_max - y_min) * plot_height

    parts = [
        f'<rect class="card" x="{x}" y="{y}" width="{width}" height="{height}"/>',
        f'<text class="chart-title" x="{x + 24}" y="{y + 31}">{escape(title)}</text>',
    ]

    for i in range(5):
        tick_value = y_min + (y_max - y_min) * i / 4
        tick_y = sy(tick_value)
        parts.append(f'<line class="grid" x1="{plot_left}" y1="{tick_y:.2f}" x2="{plot_right}" y2="{tick_y:.2f}"/>')
        parts.append(f'<text class="tick" x="{plot_left - 10}" y="{tick_y + 4:.2f}" text-anchor="end">{fmt_tick(tick_value)}</text>')

    for i in range(5):
        tick_value = x_min + (x_max - x_min) * i / 4
        tick_x = sx(tick_value)
        parts.append(f'<line class="grid" x1="{tick_x:.2f}" y1="{plot_top}" x2="{tick_x:.2f}" y2="{plot_bottom}"/>')
        parts.append(f'<text class="tick" x="{tick_x:.2f}" y="{plot_bottom + 20}" text-anchor="middle">{fmt_tick(tick_value)}</text>')

    parts.append(f'<line class="axis" x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_bottom}"/>')
    parts.append(f'<line class="axis" x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_bottom}"/>')
    parts.append(f'<text class="tick" x="{plot_right}" y="{plot_bottom + 40}" text-anchor="end">{escape(x_key)}</text>')

    legend_x = x + width - 250
    legend_y = y + 28
    for index, (key, label, color) in enumerate(series):
        points = []
        for row in rows:
            value = row.get(key)
            x_value = row.get(x_key)
            if isinstance(value, (int, float)) and isinstance(x_value, (int, float)):
                points.append(f"{sx(x_value):.2f},{sy(value):.2f}")
        if points:
            parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>')
        ly = legend_y + index * 18
        parts.append(f'<line x1="{legend_x}" y1="{ly - 4}" x2="{legend_x + 24}" y2="{ly - 4}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text class="legend" x="{legend_x + 34}" y="{ly}">{escape(label)}</text>')

    return "\n".join(parts)


def bar_chart_group(title, values, x, y, width, height, ymin=None, ymax=None):
    values = [(label, value, color) for label, value, color in values if value is not None]
    if not values:
        return ""

    plot_left = x + 62
    plot_top = y + 52
    plot_width = width - 92
    plot_height = height - 104
    plot_bottom = plot_top + plot_height
    y_min, y_max = nice_bounds([value for _label, value, _color in values], ymin, ymax)
    if ymin == 0:
        y_min = 0

    def sy(value):
        return plot_bottom - (float(value) - y_min) / (y_max - y_min) * plot_height

    parts = [
        f'<rect class="card" x="{x}" y="{y}" width="{width}" height="{height}"/>',
        f'<text class="chart-title" x="{x + 24}" y="{y + 31}">{escape(title)}</text>',
    ]

    for i in range(5):
        tick_value = y_min + (y_max - y_min) * i / 4
        tick_y = sy(tick_value)
        parts.append(f'<line class="grid" x1="{plot_left}" y1="{tick_y:.2f}" x2="{plot_left + plot_width}" y2="{tick_y:.2f}"/>')
        parts.append(f'<text class="tick" x="{plot_left - 10}" y="{tick_y + 4:.2f}" text-anchor="end">{fmt_tick(tick_value)}</text>')

    bar_gap = 24
    bar_width = max(30, (plot_width - bar_gap * (len(values) + 1)) / len(values))
    for index, (label, value, color) in enumerate(values):
        bx = plot_left + bar_gap + index * (bar_width + bar_gap)
        by = sy(value)
        bh = plot_bottom - by
        parts.append(f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bar_width:.2f}" height="{bh:.2f}" fill="{color}" rx="5"/>')
        parts.append(f'<text class="bar-label" x="{bx + bar_width / 2:.2f}" y="{by - 8:.2f}" text-anchor="middle">{fmt_tick(value)}</text>')
        parts.append(f'<text class="tick" x="{bx + bar_width / 2:.2f}" y="{plot_bottom + 22}" text-anchor="middle">{escape(label)}</text>')

    parts.append(f'<line class="axis" x1="{plot_left}" y1="{plot_bottom}" x2="{plot_left + plot_width}" y2="{plot_bottom}"/>')
    parts.append(f'<line class="axis" x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_bottom}"/>')
    return "\n".join(parts)


def plot_training_metrics(log_path, out_dir):
    rows = read_metric_rows(log_path)
    if not rows:
        raise ValueError(f"No rows found in {log_path}")

    body = "\n".join([
        '<text class="title" x="48" y="54">GAN Training Metrics</text>',
        f'<text class="subtitle" x="48" y="80">Source: {escape(str(log_path))}</text>',
        line_chart_group(
            "Loss Curves",
            rows,
            "epoch",
            [
                ("loss_D", "Discriminator loss", "#2563eb"),
                ("loss_G", "Generator loss", "#e11d48"),
            ],
            48,
            112,
            1320,
            270,
        ),
        line_chart_group(
            "Discriminator Logit Scores",
            rows,
            "epoch",
            [
                ("D_real", "D(real)", "#16a34a"),
                ("D_fake", "D(fake)", "#f97316"),
            ],
            48,
            410,
            1320,
            270,
        ),
        line_chart_group(
            "R1 Gradient Penalty",
            rows,
            "epoch",
            [("R1", "R1", "#7c3aed")],
            48,
            708,
            1320,
            270,
            y_bounds=(0, None),
        ),
        '<text class="note" x="48" y="1025">Accuracy, recall, FID, and Inception Score are evaluation metrics; they are not present in the original training CSV unless computed separately.</text>',
    ])

    output_path = Path(out_dir) / "training_metrics.svg"
    write_svg(output_path, 1416, 1060, body)
    return output_path


def image_paths(root):
    return sorted(
        path
        for path in Path(root).rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def build_eval_transform(image_size, preset):
    from torchvision import transforms

    steps = []
    if preset == "face":
        steps.extend([
            transforms.CenterCrop(178),
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        ])
    elif preset == "resize":
        steps.append(
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC)
        )
    else:
        raise ValueError("transform preset must be one of: face, resize")

    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    return transforms.Compose(steps)


def build_inception_eval_transform(preset):
    from torchvision import transforms

    steps = []
    if preset == "face":
        steps.extend([
            transforms.CenterCrop(178),
            transforms.Resize((299, 299), interpolation=transforms.InterpolationMode.BICUBIC),
        ])
    elif preset == "resize":
        steps.append(
            transforms.Resize((299, 299), interpolation=transforms.InterpolationMode.BICUBIC)
        )
    else:
        raise ValueError("transform preset must be one of: face, resize")

    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transforms.Compose(steps)


def load_state_dict(model, checkpoint_path, device):
    import torch

    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def compute_discriminator_metrics(args, generator, device):
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    from model import Discriminator

    class RealImageDataset(Dataset):
        def __init__(self, root, image_size, limit):
            paths = image_paths(root)
            if not paths:
                raise ValueError(f"No images found under {root}")
            self.paths = paths[:limit]
            self.transform = build_eval_transform(image_size, args.transform_preset)

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, index):
            with Image.open(self.paths[index]) as image:
                return self.transform(image.convert("RGB"))

    discriminator = Discriminator(image_size=args.image_size).to(device)
    discriminator = load_state_dict(discriminator, args.discriminator, device)

    real_dataset = RealImageDataset(args.dataset, args.image_size, args.num_images)
    real_loader = DataLoader(real_dataset, batch_size=args.batch_size, shuffle=False)

    real_logits = []
    fake_logits = []

    with torch.no_grad():
        for real in real_loader:
            logits = discriminator(real.to(device))
            real_logits.append(logits.detach().cpu())

        remaining = len(real_dataset)
        while remaining > 0:
            batch = min(args.batch_size, remaining)
            noise = torch.randn(batch, args.latent_dim, device=device)
            fake = generator(noise)
            logits = discriminator(fake)
            fake_logits.append(logits.detach().cpu())
            remaining -= batch

    real_logits = torch.cat(real_logits)
    fake_logits = torch.cat(fake_logits)
    real_pred_real = real_logits > 0
    fake_pred_fake = fake_logits <= 0
    fake_pred_real = fake_logits > 0

    real_correct = real_pred_real.sum().item()
    fake_correct = fake_pred_fake.sum().item()
    predicted_real = real_pred_real.sum().item() + fake_pred_real.sum().item()

    total = real_logits.numel() + fake_logits.numel()
    accuracy = (real_correct + fake_correct) / total
    real_recall = real_correct / real_logits.numel()
    fake_recall = fake_correct / fake_logits.numel()
    real_precision = real_correct / predicted_real if predicted_real else 0.0

    return {
        "num_eval_images": len(real_dataset),
        "disc_accuracy": accuracy,
        "real_recall": real_recall,
        "fake_recall": fake_recall,
        "real_precision": real_precision,
        "D_real_eval": real_logits.mean().item(),
        "D_fake_eval": fake_logits.mean().item(),
    }


def inception_weight_cache_status():
    import torch
    from torchvision.models import Inception_V3_Weights

    weights = Inception_V3_Weights.DEFAULT
    filename = weights.url.rsplit("/", 1)[-1]
    checkpoint_path = Path(torch.hub.get_dir()) / "checkpoints" / filename
    return checkpoint_path.exists(), checkpoint_path


def matrix_sqrt_psd(matrix):
    import numpy as np

    matrix = (matrix + matrix.T) * 0.5
    values, vectors = np.linalg.eigh(matrix)
    values = np.clip(values, 0, None)
    return (vectors * np.sqrt(values)) @ vectors.T


def frechet_distance(real_features, fake_features):
    import numpy as np

    real_features = real_features.astype(np.float64)
    fake_features = fake_features.astype(np.float64)
    real_mu = real_features.mean(axis=0)
    fake_mu = fake_features.mean(axis=0)
    real_cov = np.cov(real_features, rowvar=False)
    fake_cov = np.cov(fake_features, rowvar=False)

    eps = 1e-6
    real_cov = real_cov + np.eye(real_cov.shape[0]) * eps
    fake_cov = fake_cov + np.eye(fake_cov.shape[0]) * eps
    real_sqrt = matrix_sqrt_psd(real_cov)
    cov_mean = matrix_sqrt_psd(real_sqrt @ fake_cov @ real_sqrt)
    diff = real_mu - fake_mu
    fid = diff.dot(diff) + np.trace(real_cov + fake_cov - 2.0 * cov_mean)
    return float(max(fid, 0.0))


def inception_score(probabilities, splits=10):
    import numpy as np

    probabilities = np.asarray(probabilities, dtype=np.float64)
    splits = max(1, min(splits, len(probabilities)))
    scores = []
    eps = 1e-16
    for part in np.array_split(probabilities, splits):
        py = part.mean(axis=0, keepdims=True)
        kl = part * (np.log(part + eps) - np.log(py + eps))
        scores.append(exp(float(kl.sum(axis=1).mean())))
    return float(np.mean(scores)), float(np.std(scores))


def compute_inception_metrics(args, generator, device):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models import Inception_V3_Weights, inception_v3

    class InceptionRealDataset(Dataset):
        def __init__(self, root, limit):
            paths = image_paths(root)
            if not paths:
                raise ValueError(f"No images found under {root}")
            self.paths = paths[:limit]
            self.transform = build_inception_eval_transform(args.transform_preset)

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, index):
            with Image.open(self.paths[index]) as image:
                return self.transform(image.convert("RGB"))

    cached, checkpoint_path = inception_weight_cache_status()
    if args.inception_metrics == "off":
        return {}, "FID/IS skipped because --inception-metrics=off."
    if args.inception_metrics == "auto" and not cached:
        return {}, (
            "FID/IS skipped because pretrained Inception weights are not cached. "
            f"Expected cache file: {checkpoint_path}. Run with --inception-metrics=on to let torchvision download them."
        )

    weights = Inception_V3_Weights.DEFAULT
    inception = inception_v3(weights=weights, transform_input=False).to(device)
    inception.eval()

    real_dataset = InceptionRealDataset(args.dataset, args.num_images)
    real_loader = DataLoader(real_dataset, batch_size=args.batch_size, shuffle=False)

    def collect_features_and_probs(batch_iterator):
        features = []
        probabilities = []

        def capture_features(_module, _inputs, output):
            features.append(torch.flatten(output, 1).detach().cpu())

        hook = inception.avgpool.register_forward_hook(capture_features)
        try:
            with torch.no_grad():
                for batch in batch_iterator:
                    logits = inception(batch.to(device))
                    probabilities.append(F.softmax(logits, dim=1).detach().cpu())
        finally:
            hook.remove()

        return torch.cat(features).numpy(), torch.cat(probabilities).numpy()

    def fake_batches():
        remaining = len(real_dataset)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        with torch.no_grad():
            while remaining > 0:
                batch = min(args.batch_size, remaining)
                noise = torch.randn(batch, args.latent_dim, device=device)
                fake = generator(noise)
                fake = (fake + 1.0).clamp(0.0, 2.0) * 0.5
                fake = F.interpolate(fake, size=(299, 299), mode="bilinear", align_corners=False)
                yield (fake - mean) / std
                remaining -= batch

    real_features, _real_probs = collect_features_and_probs(real_loader)
    fake_features, fake_probs = collect_features_and_probs(fake_batches())

    fid = frechet_distance(real_features, fake_features)
    is_mean, is_std = inception_score(fake_probs, splits=args.inception_splits)
    return {
        "fid": fid,
        "inception_score": is_mean,
        "inception_score_std": is_std,
    }, f"FID/IS computed with {len(real_dataset)} real and fake images."


def compute_eval_metrics(args):
    import torch

    from model import Generator

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator_profile = args.generator_profile
    if generator_profile == "auto":
        generator_profile = infer_generator_profile(args.generator)

    generator = Generator(
        args.latent_dim,
        image_size=args.image_size,
        channel_profile=generator_profile,
    ).to(device)
    generator = load_state_dict(generator, args.generator, device)

    metrics = {
        "run": args.run_name,
        "generator": args.generator,
        "discriminator": args.discriminator,
        "generator_profile": generator_profile,
        "image_size": args.image_size,
        "latent_dim": args.latent_dim,
        "device": device,
    }
    metrics.update(compute_discriminator_metrics(args, generator, device))
    inception_metrics, message = compute_inception_metrics(args, generator, device)
    metrics.update(inception_metrics)
    return metrics, message


def write_eval_metrics_csv(path, metrics):
    keys = [
        "run",
        "generator",
        "discriminator",
        "generator_profile",
        "image_size",
        "latent_dim",
        "num_eval_images",
        "device",
        "disc_accuracy",
        "real_recall",
        "fake_recall",
        "real_precision",
        "D_real_eval",
        "D_fake_eval",
        "fid",
        "inception_score",
        "inception_score_std",
    ]
    with Path(path).open("w", newline="") as csv_file:
        writer = DictWriter(csv_file, fieldnames=keys)
        writer.writeheader()
        writer.writerow({key: metrics.get(key, "") for key in keys})


def plot_eval_metrics(eval_csv_path, out_dir):
    rows = read_metric_rows(eval_csv_path)
    if not rows:
        return None

    row = rows[-1]
    note = (
        "For this GAN, accuracy and recall use D(logit) > 0 as real and "
        "D(logit) <= 0 as fake. FID/IS use ImageNet Inception features, "
        "so treat them as relative signals for Pokemon-like images."
    )
    body = "\n".join([
        '<text class="title" x="48" y="54">GAN Evaluation Metrics</text>',
        f'<text class="subtitle" x="48" y="80">Source: {escape(str(eval_csv_path))}</text>',
        bar_chart_group(
            "Discriminator Classification Metrics",
            [
                ("accuracy", row.get("disc_accuracy"), "#2563eb"),
                ("real recall", row.get("real_recall"), "#16a34a"),
                ("fake recall", row.get("fake_recall"), "#f97316"),
                ("real precision", row.get("real_precision"), "#7c3aed"),
            ],
            48,
            112,
            1320,
            300,
            ymin=0,
            ymax=1,
        ),
        bar_chart_group(
            "FID, Lower Is Better",
            [("FID", row.get("fid"), "#dc2626")],
            48,
            442,
            640,
            280,
            ymin=0,
        ),
        bar_chart_group(
            "Inception Score, Higher Is Better",
            [("IS", row.get("inception_score"), "#0891b2")],
            728,
            442,
            640,
            280,
            ymin=0,
        ),
        f'<text class="note" x="48" y="770">{escape(note)}</text>',
    ])
    output_path = Path(out_dir) / "evaluation_metrics.svg"
    write_svg(output_path, 1416, 820, body)
    return output_path


def main():
    parser = ArgumentParser(description="Plot and evaluate metrics for this GAN project.")
    parser.add_argument("--log", default="training_log_celeba_64_improved.csv")
    parser.add_argument("--dataset", default="dataset/celeba")
    parser.add_argument("--out-dir", default="metrics_plots")
    parser.add_argument("--eval-csv", default=None)
    parser.add_argument("--compute-eval", action="store_true")
    parser.add_argument("--run-name", default="celeba_64_improved")
    parser.add_argument("--generator", default=None)
    parser.add_argument("--discriminator", default=None)
    parser.add_argument("--generator-profile", choices=["auto", "improved", "legacy"], default="auto")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--num-images", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--transform-preset", choices=["face", "resize"], default="face")
    parser.add_argument("--inception-metrics", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--inception-splits", type=int, default=10)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    if args.eval_csv is None:
        args.eval_csv = str(out_dir / "evaluation_metrics.csv")

    if args.generator is None:
        args.generator = first_existing([
            "generator_ema_celeba_64_improved.pth",
            "generator_ema_celeba_64_improved_latest.pth",
            "generator_celeba_64_improved.pth",
            "generator_celeba_64_improved_latest.pth",
        ])
    if args.discriminator is None:
        args.discriminator = first_existing([
            "discriminator_celeba_64_improved.pth",
            "discriminator_celeba_64_improved_latest.pth",
        ])

    outputs = []
    if Path(args.log).exists():
        outputs.append(plot_training_metrics(args.log, out_dir))
    else:
        print(f"Training log not found: {args.log}")

    if args.compute_eval:
        metrics, inception_message = compute_eval_metrics(args)
        write_eval_metrics_csv(args.eval_csv, metrics)
        print(inception_message)

    if Path(args.eval_csv).exists():
        eval_plot = plot_eval_metrics(args.eval_csv, out_dir)
        if eval_plot is not None:
            outputs.append(eval_plot)
    elif not args.compute_eval:
        print("Evaluation metrics not found. Add --compute-eval to compute accuracy/recall and optional FID/IS.")

    for output in outputs:
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
