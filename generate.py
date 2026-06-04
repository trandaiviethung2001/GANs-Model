from argparse import ArgumentParser
from pathlib import Path

import torch
import torchvision

from model import Discriminator, Generator


def first_existing(paths):
    for path in paths:
        if Path(path).exists():
            return path
    return None


def infer_generator_profile(checkpoint_path):
    name = Path(checkpoint_path).name.lower()
    if "improved" in name or "ema" in name:
        return "improved"
    return "legacy"


def load_model(model, checkpoint_path, device):
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def main():
    parser = ArgumentParser(description="Generate images from a trained GAN.")
    parser.add_argument("--generator", default=None)
    parser.add_argument("--discriminator", default=None)
    parser.add_argument("--out-dir", default="generated_samples_celeba_64")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--generator-profile",
        choices=["auto", "improved", "legacy"],
        default="auto",
    )
    parser.add_argument("--rank-with-discriminator", action="store_true")
    args = parser.parse_args()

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

    if args.generator is None:
        raise FileNotFoundError(
            "No generator checkpoint found. Train CelebA first, or pass --generator."
        )

    if args.rank_with_discriminator and args.discriminator is None:
        raise FileNotFoundError(
            "No discriminator checkpoint found. Pass --discriminator or omit --rank-with-discriminator."
        )

    generator_profile = args.generator_profile
    if generator_profile == "auto":
        generator_profile = infer_generator_profile(args.generator)

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    generator = Generator(
        args.latent_dim,
        image_size=args.image_size,
        channel_profile=generator_profile,
    ).to(device)
    generator = load_model(generator, args.generator, device)

    candidates = max(args.num_images, args.candidates)

    with torch.no_grad():
        noise = torch.randn(candidates, args.latent_dim, device=device)
        images = generator(noise)

        scores = None
        if args.rank_with_discriminator:
            discriminator = Discriminator(image_size=args.image_size).to(device)
            discriminator = load_model(discriminator, args.discriminator, device)

            scores = discriminator(images).detach()
            top_indices = torch.topk(scores, args.num_images).indices
            images = images[top_indices]
            scores = scores[top_indices]
        else:
            images = images[:args.num_images]

        grid_path = out_dir / "grid.png"
        torchvision.utils.save_image(
            images,
            grid_path,
            nrow=4,
            normalize=True,
            value_range=(-1, 1),
        )

        for i, image in enumerate(images):
            torchvision.utils.save_image(
                image,
                out_dir / f"image_{i:03d}.png",
                normalize=True,
                value_range=(-1, 1),
            )

    print(f"Saved grid to: {grid_path}")
    print(f"Saved individual images to: {out_dir}")
    print(f"Used generator: {args.generator} ({generator_profile})")

    if scores is not None:
        score_text = ", ".join(f"{score:.3f}" for score in scores.cpu().tolist())
        print(f"Discriminator scores: {score_text}")


if __name__ == "__main__":
    main()
