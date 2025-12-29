from config import Config
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def build_dataloader(cfg: Config):
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(cfg.image_size, 4),
            transforms.RandomHorizontalFlip(),
            transforms.AutoAugment(),
            transforms.ToTensor(),
            transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]),
        ]
    )
    train_dataset = datasets.CIFAR10(
        cfg.data_path, train=True, download=True, transform=train_transform
    )
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=True,
    )

    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]),
        ]
    )
    test_dataset = datasets.CIFAR10(
        cfg.data_path, train=False, download=True, transform=test_transform
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        num_workers=cfg.num_workers,
        drop_last=False,
    )

    return train_loader, test_loader
