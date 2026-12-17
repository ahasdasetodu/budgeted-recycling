"""FashionMNIST, downloaded to data/ on first use, as normalised tensors."""

from torchvision import datasets

from core.utils import project_path

MEAN, STD = 0.2860, 0.3530


def load(root="data"):
    """(train, test) torchvision datasets (raw uint8 images in .data, labels in .targets)."""
    root = project_path(root)
    return datasets.FashionMNIST(root, train=True, download=True), datasets.FashionMNIST(root, train=False, download=True)


def normalised(ds):
    """(N, 28, 28) float images, normalised with the training-set mean and std."""
    return ((ds.data.float() / 255.0) - MEAN) / STD
