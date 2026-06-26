from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
KNOWN_LABELS = ["Catla", "CommonCarp", "Ilish", "Mori", "Rohu", "SilverCarp"]
LABEL_ALIASES = {
    "catla": "Catla",
    "commoncarp": "CommonCarp",
    "commancarp": "CommonCarp",
    "ilish": "Ilish",
    "hilsa": "Ilish",
    "mori": "Mori",
    "rohu": "Rohu",
    "silvercarp": "SilverCarp",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def infer_label(path: Path) -> str | None:
    normalized = re.sub(r"[^a-z]", "", path.stem.lower())
    for alias, label in LABEL_ALIASES.items():
        if alias in normalized:
            return label
    return None


def discover_samples(train_dir: Path, synthetic_dir: Path) -> tuple[list[dict], dict]:
    samples: list[dict] = []
    skipped_synthetic: list[str] = []

    for source, root in (("trainA", train_dir), ("fish_sys", synthetic_dir)):
        if not root.exists():
            continue
        for path in sorted(root.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label = infer_label(path)
            if label is None:
                if source == "fish_sys":
                    skipped_synthetic.append(path.name)
                continue
            samples.append({"path": str(path), "label": label, "source": source})

    audit = {
        "total_labeled": len(samples),
        "by_label": dict(Counter(sample["label"] for sample in samples)),
        "by_source": dict(Counter(sample["source"] for sample in samples)),
        "skipped_unlabeled_synthetic": skipped_synthetic,
    }
    return samples, audit


class MurkyWaterOverlay:
    def __init__(self, probability: float = 0.45) -> None:
        self.probability = probability

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() > self.probability:
            return image

        image = image.convert("RGB")
        arr = np.asarray(image).astype(np.float32)
        tint = np.array([72, 91, 92], dtype=np.float32)
        alpha = random.uniform(0.18, 0.42)
        arr = arr * (1.0 - alpha) + tint * alpha

        noise = np.random.normal(0, random.uniform(4, 12), arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        output = Image.fromarray(arr)
        if random.random() < 0.35:
            output = output.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.8)))
        return output


class FishDataset(Dataset):
    def __init__(self, samples: list[dict], label_to_idx: dict[str, int], transform=None) -> None:
        self.samples = samples
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image = Image.open(sample["path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.label_to_idx[sample["label"]]


class FishDoorbellNet(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.38),
            nn.Linear(192, 96),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(96, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(num_classes: int, pretrained: bool = False) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.35),
        nn.Linear(in_features, 192),
        nn.SiLU(),
        nn.Dropout(0.25),
        nn.Linear(192, num_classes),
    )
    return model


def build_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            MurkyWaterOverlay(probability=0.55),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            transforms.RandomAffine(degrees=0, translate=(0.07, 0.07), scale=(0.86, 1.12)),
            transforms.ColorJitter(brightness=0.18, contrast=0.2, saturation=0.18),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.18, scale=(0.02, 0.08), ratio=(0.5, 1.8), value="random"),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, eval_tf


def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total = 0
    correct = 0
    losses = []
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            losses.append(criterion(logits, labels).item())
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.numel()
    return float(np.mean(losses)), correct / max(total, 1)


def write_metadata(
    output_dir: Path,
    labels: dict[int, str],
    label_to_idx: dict[str, int],
    image_size: int,
    best_epoch: int,
    best_val: float,
    audit: dict,
    history: list[dict],
) -> None:
    metadata = {
        "labels": labels,
        "label_to_idx": label_to_idx,
        "image_size": image_size,
        "model": "resnet18_transfer",
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "audit": audit,
        "history": history,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Fish Doorbell classifier.")
    parser.add_argument("--train-dir", default="trainA")
    parser.add_argument("--synthetic-dir", default="fish_sys - Copy")
    parser.add_argument("--output-dir", default="model_artifacts")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples, audit = discover_samples(Path(args.train_dir), Path(args.synthetic_dir))
    if len(samples) < 12:
        raise RuntimeError("Not enough labeled images were found for training.")

    labels = sorted({sample["label"] for sample in samples})
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}

    y = [sample["label"] for sample in samples]
    train_samples, val_samples = train_test_split(
        samples, test_size=0.2, random_state=args.seed, stratify=y
    )

    train_tf, eval_tf = build_transforms(args.image_size)
    train_dataset = FishDataset(train_samples, label_to_idx, train_tf)
    val_dataset = FishDataset(val_samples, label_to_idx, eval_tf)

    counts = Counter(sample["label"] for sample in train_samples)
    sample_weights = [1.0 / counts[sample["label"]] for sample in train_samples]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(len(labels), pretrained=not args.no_pretrained).to(device)
    class_weights = torch.tensor([1.0 / Counter(y)[label] for label in labels], dtype=torch.float32)
    class_weights = class_weights / class_weights.sum() * len(labels)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.08)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1.5e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.45)

    best_val = float("inf")
    best_epoch = 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for images, labels_tensor in train_loader:
            images = images.to(device)
            labels_tensor = labels_tensor.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels_tensor)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            train_losses.append(loss.item())

        val_loss, val_acc = accuracy(model, val_loader, device)
        scheduler.step(val_loss)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
            "val_accuracy": val_acc,
        }
        history.append(row)
        print(
            f"epoch={epoch:02d} train_loss={row['train_loss']:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}",
            flush=True,
        )

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), output_dir / "fish_doorbell_model.pt")
            write_metadata(
                output_dir,
                idx_to_label,
                label_to_idx,
                args.image_size,
                best_epoch,
                best_val,
                audit,
                history,
            )
        elif epoch - best_epoch >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
            break

    write_metadata(
        output_dir,
        idx_to_label,
        label_to_idx,
        args.image_size,
        best_epoch,
        best_val,
        audit,
        history,
    )
    print(f"Saved model and metadata to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
