"""GPU-resident CIFAR-10 loading.

The whole (small) dataset is copied to the GPU once, and batching, shuffling and
augmentation all happen there, so the GPU never waits on CPU-side data loading.
Drop-in replacement for dataloader.Dataloader_cifar: the returned loaders can be
iterated as (inputs, labels) and have a .dataset with len().
"""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

from dataloader import make_splits


def to_gpu_tensors(images, targets, device):
    """uint8 NHWC numpy images -> uint8 NCHW tensor on device (converted to float per batch)."""
    x = torch.from_numpy(np.ascontiguousarray(images)).to(device).permute(0, 3, 1, 2).contiguous()
    y = torch.as_tensor(targets, dtype=torch.long, device=device)
    return x, y


def gpu_augment(x):
    """RandomCrop(32, padding=4) + RandomHorizontalFlip on a whole NCHW batch."""
    N = x.size(0)
    x = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (N,), device=x.device)
    j = torch.randint(0, 9, (N,), device=x.device)
    r = torch.arange(32, device=x.device)
    rows = (i[:, None] + r)[:, None, :, None]
    cols = (j[:, None] + r)[:, None, None, :]
    n = torch.arange(N, device=x.device)[:, None, None, None]
    c = torch.arange(3, device=x.device)[None, :, None, None]
    x = x[n, c, rows, cols]
    flip = torch.rand(N, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], x.flip(3), x)


class GPULoader:
    """Iterates (inputs, labels) batches from tensors that already live on the GPU."""

    def __init__(self, x, y, batch_size, shuffle=False, augment=False):
        self.x, self.y = x, y
        self.dataset = y  # train_model / main use len(loader.dataset)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment

    def __len__(self):
        return (len(self.y) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.y)
        order = torch.randperm(n, device=self.y.device) if self.shuffle else torch.arange(n, device=self.y.device)
        for k in range(0, n, self.batch_size):
            idx = order[k:k + self.batch_size]
            xb = self.x[idx].float().div_(255)  # same scaling as transforms.ToTensor()
            if self.augment:
                xb = gpu_augment(xb)
            yield xb, self.y[idx]


def Dataloader_cifar_gpu(device, batch_size=512, eval_batch_size=1024, minority_class=6,
                         n_minority=100, n_val_per_class=500, dev_seed=42, train_seed=0, root="./data"):
    """Unbalanced CIFAR-10:
      1. remove a balanced val set of n_val_per_class images/class (without replacement, fixed by dev_seed)
      2. from the remaining 4500/class, reduce `minority_class` to n_minority images; other classes keep all
    The selection itself is dataloader.make_splits; train_seed picks which minority images are kept.
    """
    train_dataset = datasets.CIFAR10(root, download=True, train=True)
    test_dataset = datasets.CIFAR10(root, download=True, train=False)
    all_targets = np.asarray(train_dataset.targets)

    # make_splits sizes the minority class as round(n_major / ratio); pick the ratio that gives n_minority
    n_major = np.bincount(all_targets).min() - n_val_per_class   # 4500
    train_idx, val_idx, train_counts = make_splits(
        all_targets, minority_class=minority_class, ratio=n_major / n_minority,
        n_dev_per_class=n_val_per_class, dev_seed=dev_seed, train_seed=train_seed)
    assert train_counts[minority_class] == n_minority, train_counts
    assert len(np.intersect1d(train_idx, val_idx)) == 0

    train_x, train_y = to_gpu_tensors(train_dataset.data[train_idx], all_targets[train_idx], device)
    val_x, val_y = to_gpu_tensors(train_dataset.data[val_idx], all_targets[val_idx], device)  # never augmented
    test_x, test_y = to_gpu_tensors(test_dataset.data, test_dataset.targets, device)

    print(f"Training Set Size : {len(train_y)}  per class: {train_counts}", end="\n\n")
    print(f"Validation Set Size : {len(val_y)}  ({n_val_per_class}/class)", end="\n\n")
    print(f"Test Set Size : {len(test_y)}")

    train_loader = GPULoader(train_x, train_y, batch_size, shuffle=True, augment=True)
    val_loader = GPULoader(val_x, val_y, eval_batch_size)
    test_loader = GPULoader(test_x, test_y, eval_batch_size)
    return train_loader, val_loader, test_loader
