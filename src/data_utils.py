import torch
from torch.utils.data import Subset, DataLoader
from torchvision import datasets, transforms
import numpy as np


def load_dataset(dataset_name, data_dir):
    """Return train_dataset, test_dataset, num_classes"""
    if dataset_name == 'mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
        test = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
        num_classes = 10
    elif dataset_name == 'cifar10':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        train = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform_train)
        test = datasets.CIFAR10(data_dir, train=False, download=True, transform=transform_test)
        num_classes = 10
    elif dataset_name == 'cifar100':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        train = datasets.CIFAR100(data_dir, train=True, download=True, transform=transform_train)
        test = datasets.CIFAR100(data_dir, train=False, download=True, transform=transform_test)
        num_classes = 100
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return train, test, num_classes


def get_non_iid_partition(dataset, num_clients, num_classes, dirichlet_alpha):
    """
    Partition dataset among clients using Dirichlet distribution.
    Returns list of indices for each client.
    """
    labels = np.array(dataset.targets) if hasattr(dataset, 'targets') else np.array(dataset.train_labels)
    n_samples = len(labels)
    client_indices = [[] for _ in range(num_clients)]

    # For each class, split samples among clients according to Dirichlet
    class_indices = [np.where(labels == c)[0] for c in range(num_classes)]
    for c in range(num_classes):
        proportions = np.random.dirichlet([dirichlet_alpha] * num_clients)
        # Assign each sample to a client based on multinomial distribution
        samples_c = class_indices[c]
        np.random.shuffle(samples_c)
        splits = (np.cumsum(proportions) * len(samples_c)).astype(int)[:-1]
        indices_split = np.split(samples_c, splits)
        for client_id, indices in enumerate(indices_split):
            client_indices[client_id].extend(indices.tolist())

    # Remove clients with empty data? (Dirichlet may produce zero for some)
    # For simplicity we ensure each client has at least one sample
    for client_id in range(num_clients):
        if len(client_indices[client_id]) == 0:
            # assign a random sample from class 0
            client_indices[client_id].append(class_indices[0][0])

    return [np.array(indices) for indices in client_indices]


def get_dataloader(dataset, indices, batch_size, shuffle=True):
    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle, num_workers=2)