from argparse import ArgumentParser
from pathlib import Path

import copy
import csv
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader

from load_data import build_dataset
from model import Discriminator, Generator, weights_init


def update_ema(ema_model, model, decay):
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data.mul_(decay).add_(param.data, alpha=1.0 - decay)

        for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
            ema_buffer.copy_(buffer)


def random_horizontal_flip(x, p=0.5):
    mask = torch.rand(x.size(0), 1, 1, 1, device=x.device) < p
    return torch.where(mask, x.flip(-1), x)


def random_translate(x, max_shift_ratio=0.0625):
    max_shift = max(1, int(x.size(-1) * max_shift_ratio))
    batch, _, height, width = x.shape
    padded = F.pad(
        x,
        (max_shift, max_shift, max_shift, max_shift),
        mode="reflect",
    )

    offsets_y = torch.randint(0, max_shift * 2 + 1, (batch,), device=x.device)
    offsets_x = torch.randint(0, max_shift * 2 + 1, (batch,), device=x.device)

    crops = []
    for i in range(batch):
        top = int(offsets_y[i].item())
        left = int(offsets_x[i].item())
        crops.append(padded[i:i + 1, :, top:top + height, left:left + width])

    return torch.cat(crops, dim=0)


def augment_for_discriminator(x):
    x = random_horizontal_flip(x)
    x = random_translate(x)
    return x


def parse_args():
    parser = ArgumentParser(description="Train the residual GAN on CelebA or another image dataset.")
    parser.add_argument("--data-root", default="dataset/celeba")
    parser.add_argument(
        "--dataset-type",
        choices=["flat-folder", "celeba", "imagefolder"],
        default="flat-folder",
        help=(
            "flat-folder recursively reads images, celeba uses torchvision.datasets.CelebA, "
            "and imagefolder expects class subfolders."
        ),
    )
    parser.add_argument(
        "--transform-preset",
        choices=["auto", "face", "resize"],
        default="face",
        help="face center-crops CelebA aligned images before resizing.",
    )
    parser.add_argument("--download", action="store_true", help="Only used with --dataset-type celeba.")
    parser.add_argument("--split", default="all", choices=["train", "valid", "test", "all"])
    parser.add_argument("--limit-images", type=int, default=None)

    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=64, choices=[64, 128, 256])
    parser.add_argument("--generator-profile", choices=["improved", "legacy"], default="improved")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--n-disc-steps", type=int, default=1)
    parser.add_argument("--r1-gamma", type=float, default=5.0)
    parser.add_argument("--r1-interval", type=int, default=16)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--lr-g", type=float, default=0.0001)
    parser.add_argument("--lr-d", type=float, default=0.0002)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def make_loader(args, device):
    dataset = build_dataset(
        data_root=args.data_root,
        dataset_type=args.dataset_type,
        image_size=args.image_size,
        transform_preset=args.transform_preset,
        download=args.download,
        split=args.split,
        limit=args.limit_images,
    )
    drop_last = len(dataset) >= args.batch_size
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=drop_last,
        pin_memory=(device == "cuda"),
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
    )
    return dataset, loader


def save_samples_and_checkpoints(
    G,
    G_ema,
    D,
    fixed_noise,
    sample_dir,
    epoch,
    run_name,
):
    with torch.no_grad():
        raw_sample_images = G(fixed_noise)
        ema_sample_images = G_ema(fixed_noise)
        torchvision.utils.save_image(
            raw_sample_images,
            str(sample_dir / f"generated_raw_{epoch:04d}.png"),
            nrow=4,
            normalize=True,
            value_range=(-1, 1),
        )
        torchvision.utils.save_image(
            ema_sample_images,
            str(sample_dir / f"generated_ema_{epoch:04d}.png"),
            nrow=4,
            normalize=True,
            value_range=(-1, 1),
        )

        torch.save(G.state_dict(), f"generator_{run_name}_latest.pth")
        torch.save(G_ema.state_dict(), f"generator_ema_{run_name}_latest.pth")
        torch.save(D.state_dict(), f"discriminator_{run_name}_latest.pth")


def main():
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    run_name = args.run_name or f"celeba_{args.image_size}_{args.generator_profile}"
    sample_dir = Path(f"samples_{run_name}")
    sample_dir.mkdir(exist_ok=True)
    log_path = Path(f"training_log_{run_name}.csv")

    dataset, loader = make_loader(args, device)

    G = Generator(
        args.latent_dim,
        image_size=args.image_size,
        channel_profile=args.generator_profile,
    ).to(device)
    D = Discriminator(image_size=args.image_size).to(device)

    G.apply(weights_init)
    D.apply(weights_init)

    G_ema = copy.deepcopy(G).to(device)
    G_ema.eval()
    for param in G_ema.parameters():
        param.requires_grad_(False)

    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr_g, betas=(0.0, 0.9))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr_d, betas=(0.0, 0.9))

    fixed_noise = torch.randn(16, args.latent_dim, device=device)
    global_step = 0

    print(
        f"Training {args.image_size}x{args.image_size} GAN on {device} "
        f"with {len(dataset)} images from {args.data_root}"
    )
    print(f"Run name: {run_name}")

    if args.dry_run:
        real, _ = next(iter(loader))
        real = real.to(device)
        noise = torch.randn(real.size(0), args.latent_dim, device=device)
        fake = G(noise)
        logits = D(fake)
        print(f"Dry run real batch: {tuple(real.shape)}")
        print(f"Dry run fake batch: {tuple(fake.shape)}")
        print(f"Dry run discriminator output: {tuple(logits.shape)}")
        return

    with log_path.open("w", newline="") as log_file:
        writer = csv.writer(log_file)
        writer.writerow([
            "epoch",
            "loss_D",
            "loss_G",
            "D_real",
            "D_fake",
            "R1",
        ])

    for epoch in range(1, args.epochs + 1):
        epoch_loss_D = 0
        epoch_loss_G = 0
        epoch_real_score = 0
        epoch_fake_score = 0
        epoch_r1 = 0
        num_batches = 0
        score_batches = 0
        r1_batches = 0

        for real, _ in loader:
            real = real.to(device)
            batch = real.size(0)

            for _ in range(args.n_disc_steps):
                noise = torch.randn(batch, args.latent_dim, device=device)
                fake = G(noise).detach()

                use_r1 = global_step % args.r1_interval == 0
                real_aug = augment_for_discriminator(real).detach()
                real_aug.requires_grad_(use_r1)
                fake_aug = augment_for_discriminator(fake)

                real_logits = D(real_aug)
                fake_logits = D(fake_aug)

                loss_D = (
                    F.softplus(fake_logits).mean()
                    + F.softplus(-real_logits).mean()
                )

                if use_r1:
                    real_grad = torch.autograd.grad(
                        outputs=real_logits.sum(),
                        inputs=real_aug,
                        create_graph=True,
                        retain_graph=True,
                        only_inputs=True,
                    )[0]
                    r1_penalty = real_grad.pow(2).view(batch, -1).sum(1).mean()
                    loss_D = loss_D + 0.5 * args.r1_gamma * args.r1_interval * r1_penalty
                    epoch_r1 += r1_penalty.detach().item()
                    r1_batches += 1

                epoch_real_score += real_logits.detach().mean().item()
                epoch_fake_score += fake_logits.detach().mean().item()
                score_batches += 1

                opt_D.zero_grad(set_to_none=True)
                loss_D.backward()
                opt_D.step()
                global_step += 1
                epoch_loss_D += loss_D.item()

            noise = torch.randn(batch, args.latent_dim, device=device)
            fake = G(noise)

            fake_logits = D(augment_for_discriminator(fake))
            loss_G = F.softplus(-fake_logits).mean()

            opt_G.zero_grad(set_to_none=True)
            loss_G.backward()
            opt_G.step()
            update_ema(G_ema, G, args.ema_decay)

            epoch_loss_G += loss_G.item()
            num_batches += 1

        avg_loss_D = epoch_loss_D / score_batches
        avg_loss_G = epoch_loss_G / num_batches
        avg_real_score = epoch_real_score / score_batches
        avg_fake_score = epoch_fake_score / score_batches
        avg_r1 = epoch_r1 / max(1, r1_batches)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Loss D: {avg_loss_D:.4f} | Loss G: {avg_loss_G:.4f} | "
            f"D(real): {avg_real_score:.3f} | D(fake): {avg_fake_score:.3f} | "
            f"R1: {avg_r1:.4f}"
        )

        with log_path.open("a", newline="") as log_file:
            writer = csv.writer(log_file)
            writer.writerow([
                epoch,
                f"{avg_loss_D:.6f}",
                f"{avg_loss_G:.6f}",
                f"{avg_real_score:.6f}",
                f"{avg_fake_score:.6f}",
                f"{avg_r1:.6f}",
            ])

        if epoch == 1 or epoch % args.sample_every == 0:
            save_samples_and_checkpoints(
                G,
                G_ema,
                D,
                fixed_noise,
                sample_dir,
                epoch,
                run_name,
            )

    generator_path = f"generator_{run_name}.pth"
    generator_ema_path = f"generator_ema_{run_name}.pth"
    discriminator_path = f"discriminator_{run_name}.pth"

    torch.save(G.state_dict(), generator_path)
    torch.save(G_ema.state_dict(), generator_ema_path)
    torch.save(D.state_dict(), discriminator_path)
    print(
        f"Training complete. Models saved as {generator_path}, "
        f"{generator_ema_path}, and {discriminator_path}"
    )


if __name__ == "__main__":
    main()
