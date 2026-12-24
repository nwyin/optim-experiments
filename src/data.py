import os
import json
import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms


def get_cifar10_dataloaders(config):
    """
    Create deterministic CIFAR-10 dataloaders with train/val split
    
    Automatically adjusts num_workers based on batch_size to prevent deadlocks

    Returns: train_loader, val_loader, test_loader
    """
    data_dir = config["data_dir"]
    batch_size = config["batch_size"]
    base_num_workers = config["num_workers"]
    train_val_split = config["train_val_split"]
    
    # Adjust num_workers based on batch_size to prevent deadlocks
    # Smaller batch sizes = more iterations = higher deadlock risk
    if batch_size <= 1024:
        # For medium/large models with small batch sizes, reduce workers
        num_workers = min(base_num_workers, 4)
    elif batch_size <= 2048:
        # For small models, moderate reduction
        num_workers = min(base_num_workers, 6)  
    else:
        # For tiny models with large batch sizes, use full workers
        num_workers = base_num_workers
    
    print(f"Batch size: {batch_size}, Using {num_workers} workers (base: {base_num_workers})")

    mean = [0.4914, 0.4822, 0.4465]
    std = [0.2023, 0.1994, 0.2010]

    train_transform = transforms.Compose(
        [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean, std)]
    )

    test_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    train_dataset = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)

    test_dataset = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_transform)

    total_train = len(train_dataset)
    train_size = int(train_val_split * total_train)
    val_size = total_train - train_size

    torch.manual_seed(config["seed"])
    train_indices, val_indices = torch.utils.data.random_split(range(total_train), [train_size, val_size])
    train_indices = train_indices.indices
    val_indices = val_indices.indices

    split_info = {
        "train_indices": train_indices,
        "val_indices": val_indices,
        "train_size": len(train_indices),
        "val_size": len(val_indices),
        "seed": config["seed"],
    }

    split_path = os.path.join(config["log_dir"], "data_split.json")
    save_split_indices(split_info, split_path)

    train_subset = Subset(train_dataset, train_indices)

    val_dataset = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=False, transform=test_transform)
    val_subset = Subset(val_dataset, val_indices)

    # Deadlock prevention: persistent workers keep processes alive between epochs
    dataloader_kwargs = {
        'batch_size': batch_size,
        'num_workers': num_workers, 
        'pin_memory': True,  # Always pin memory
        'persistent_workers': num_workers > 0,  # Enable persistent workers when using multiprocessing
    }
    
    print(f"DataLoader config: num_workers={num_workers}, pin_memory=True, persistent_workers={num_workers > 0}")

    train_loader = DataLoader(train_subset, shuffle=True, **dataloader_kwargs)

    val_loader = DataLoader(val_subset, shuffle=False, **dataloader_kwargs)

    test_loader = DataLoader(test_dataset, shuffle=False, **dataloader_kwargs)

    print(f"Dataset loaded: {len(train_subset)} train, {len(val_subset)} val, {len(test_dataset)} test")
    print(f"Split indices saved to: {split_path}")

    return train_loader, val_loader, test_loader


def save_split_indices(split_info, save_path):
    """Save split indices for reproducibility"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, "w") as f:
        json.dump(split_info, f, indent=2)

    print(f"Train/val split: {split_info['train_size']}/{split_info['val_size']} (seed: {split_info['seed']})")
