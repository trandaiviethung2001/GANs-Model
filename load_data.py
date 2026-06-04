from argparse import ArgumentParser
from pathlib import Path
import shutil

from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision import transforms
from torchvision.datasets import CelebA, ImageFolder


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ImageFileDataset(Dataset):
    def __init__(self, root, transform=None, limit=None):
        self.root = Path(root)
        self.transform = transform
        self.paths = sorted(
            path
            for path in self.root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if limit is not None:
            self.paths = self.paths[:limit]

        if not self.paths:
            raise FileNotFoundError(
                f"No image files found under {self.root}. "
                "For CelebA, point --data-root at the extracted CelebA folder "
                "or at img_align_celeba."
            )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
        return image, 0


def build_transform(image_size, preset="face"):
    if preset == "auto":
        preset = "face"

    steps = []
    if preset == "face":
        steps.extend([
            transforms.CenterCrop(178),
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
        ])
    elif preset == "resize":
        steps.append(
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            )
        )
    else:
        raise ValueError("transform preset must be one of: auto, face, resize")

    steps.extend([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    return transforms.Compose(steps)


def build_dataset(
    data_root,
    dataset_type,
    image_size,
    transform_preset="auto",
    download=False,
    split="all",
    limit=None,
):
    data_root = Path(data_root)
    if transform_preset == "auto":
        transform_preset = "face" if dataset_type in {"celeba", "flat-folder"} else "resize"

    transform = build_transform(image_size, preset=transform_preset)

    if dataset_type == "celeba":
        dataset = CelebA(
            root=str(data_root),
            split=split,
            target_type="attr",
            transform=transform,
            download=download,
        )
    elif dataset_type == "flat-folder":
        dataset = ImageFileDataset(data_root, transform=transform, limit=limit)
    elif dataset_type == "imagefolder":
        dataset = ImageFolder(str(data_root), transform=transform)
    else:
        raise ValueError("dataset_type must be one of: celeba, flat-folder, imagefolder")

    if limit is not None and dataset_type != "flat-folder":
        dataset = Subset(dataset, range(min(limit, len(dataset))))

    return dataset


def download_celeba_from_kaggle(out_dir, kaggle_dataset):
    import kagglehub

    cache_path = Path(kagglehub.dataset_download(kaggle_dataset))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(cache_path, out_dir, dirs_exist_ok=True)
    return out_dir


def main():
    parser = ArgumentParser(description="Download or inspect CelebA data for GAN training.")
    parser.add_argument("--out-dir", default="dataset/celeba")
    parser.add_argument(
        "--kaggle-dataset",
        default="jessicali9530/celeba-dataset",
        help="Kaggle dataset slug used by kagglehub.",
    )
    parser.add_argument("--download-kaggle", action="store_true")
    parser.add_argument("--image-size", type=int, default=64)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.download_kaggle:
        out_dir = download_celeba_from_kaggle(out_dir, args.kaggle_dataset)
        print(f"CelebA copied to: {out_dir}")

    dataset = build_dataset(
        data_root=out_dir,
        dataset_type="flat-folder",
        image_size=args.image_size,
        transform_preset="face",
    )
    print(f"Found {len(dataset)} CelebA images under {out_dir}")
    print("Train with:")
    print(
        "  .\\.venv\\Scripts\\python.exe train.py "
        "--data-root dataset/celeba --dataset-type flat-folder --run-name celeba_64_improved"
    )


if __name__ == "__main__":
    main()
