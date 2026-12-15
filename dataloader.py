"""Rare-class CIFAR-10 splits and GPU-resident loading (research plan, Sec. 01).

Split once, before subsampling:
  * dev:    500 images per class from the official training set, fixed by split_seed
  * native: the remaining 4,500 per class (45,000)
  * scarce: native with the target class cut to n_target images (drawn by draw_seed); every
            other image is kept, so scarce is a subset of native (nested)
  * test:   the official 10,000-image test set, untouched

The whole dataset is copied to the device once; batching, shuffling and augmentation happen
there. Order and augmentation come from seeded generators, so two runs built from the same
`TrainStream` seed see identical minibatches, crops and flips (scratch vs. KD pairing).
"""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

FROG = 6
UPDATES_PER_NATIVE_EPOCH = 45_000 / 128


def make_splits(targets, target_class=FROG, n_target=100, n_dev_per_class=500,
                split_seed=42, draw_seed=1):
    """Return (native_idx, scarce_idx, dev_idx) as sorted indices into the official training set.

    dev_idx depends only on split_seed; the scarce draw depends only on draw_seed (one per
    training seed), so all seeds share one dev set and every scarce pool nests in native."""
    y = np.asarray(targets)
    split_rng = np.random.default_rng(split_seed)
    dev, native = [], []
    for c in np.unique(y):
        perm = split_rng.permutation(np.flatnonzero(y == c))
        dev.append(perm[:n_dev_per_class])
        native.append(perm[n_dev_per_class:])
    dev_idx = np.sort(np.concatenate(dev))
    native_idx = np.sort(np.concatenate(native))

    native_targets = native_idx[y[native_idx] == target_class]
    kept_targets = np.random.default_rng(draw_seed).choice(native_targets, n_target, replace=False)
    scarce_idx = np.sort(np.concatenate([native_idx[y[native_idx] != target_class], kept_targets]))
    return native_idx, scarce_idx, dev_idx


def gpu_augment(x, generator):
    """RandomCrop(32, padding=4) + RandomHorizontalFlip on a whole NCHW batch, drawn from `generator`."""
    N, C, H, W = x.shape
    x = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (N,), device=x.device, generator=generator)
    j = torch.randint(0, 9, (N,), device=x.device, generator=generator)
    rows = (i[:, None] + torch.arange(H, device=x.device))[:, None, :, None]
    cols = (j[:, None] + torch.arange(W, device=x.device))[:, None, None, :]
    n = torch.arange(N, device=x.device)[:, None, None, None]
    c = torch.arange(C, device=x.device)[None, :, None, None]
    x = x[n, c, rows, cols]
    flip = torch.rand(N, device=x.device, generator=generator) < 0.5
    return torch.where(flip[:, None, None, None], x.flip(3), x)


class TrainStream:
    """Fixed number of augmented training minibatches over fresh shuffled passes of a pool.

    Passes are concatenated, so every batch has exactly batch_size images and the scarce pool
    is cycled for the same number of updates as the native pool. Iterating twice with the same
    seed gives identical batches."""

    def __init__(self, x, y, ids, mean, std, batch_size, num_updates, seed):
        self.x, self.y, self.ids = x, y, ids
        self.mean, self.std = mean, std
        self.batch_size, self.num_updates, self.seed = batch_size, num_updates, seed

    def __len__(self):
        return self.num_updates

    def __iter__(self):
        dev = self.y.device
        order_gen = torch.Generator(device=dev).manual_seed(self.seed)
        aug_gen = torch.Generator(device=dev).manual_seed(self.seed + 1_000_003)
        n, bs = len(self.y), self.batch_size
        buf = torch.empty(0, dtype=torch.long, device=dev)
        for _ in range(self.num_updates):
            while len(buf) < bs:
                buf = torch.cat([buf, torch.randperm(n, device=dev, generator=order_gen)])
            idx, buf = buf[:bs], buf[bs:]
            xb = gpu_augment(self.x[idx].float().div_(255), aug_gen)
            yield (xb - self.mean) / self.std, self.y[idx], idx


class EvalLoader:
    """Un-augmented, unshuffled batches of (inputs, labels, image_ids)."""

    def __init__(self, x, y, ids, mean, std, batch_size=1024):
        self.x, self.y, self.ids = x, y, ids
        self.mean, self.std = mean, std
        self.batch_size = batch_size
        self.dataset = y

    def __len__(self):
        return (len(self.y) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        for k in range(0, len(self.y), self.batch_size):
            xb = self.x[k:k + self.batch_size].float().div_(255)
            yield (xb - self.mean) / self.std, self.y[k:k + self.batch_size], self.ids[k:k + self.batch_size]


def _to_device(images, targets, ids, device):
    x = torch.from_numpy(np.ascontiguousarray(images)).to(device).permute(0, 3, 1, 2).contiguous()
    y = torch.as_tensor(np.asarray(targets), dtype=torch.long, device=device)
    return x, y, torch.as_tensor(ids, dtype=torch.long, device=device)


def channel_stats(x, chunk=4096):
    """Per-channel mean and (population) std of uint8 NCHW images already on the device,
    accumulated in float64 chunk by chunk, so no full float copy of the pool is ever made."""
    total = torch.zeros(x.size(1), dtype=torch.float64, device=x.device)
    total_sq = torch.zeros_like(total)
    for k in range(0, len(x), chunk):
        xb = x[k:k + chunk].double().div_(255)
        total += xb.sum(dim=(0, 2, 3))
        total_sq += xb.square().sum(dim=(0, 2, 3))
    n = x.size(0) * x.size(2) * x.size(3)
    mean = total / n
    std = (total_sq / n - mean.square()).sqrt()
    return mean.float().view(1, -1, 1, 1), std.float().view(1, -1, 1, 1)


def load_cifar10(device, pool, draw_seed, stream_seed, num_updates, batch_size=128,
                 target_class=FROG, n_target=100, split_seed=42, root="./data", mean_std=None):
    """Training stream for `pool` ('native' or 'scarce'), plus dev and test loaders.

    Normalization uses the per-channel mean/std of the training pool, so paired methods on one
    pool share it; pass mean_std=(mean, std) to reuse saved values instead. Image ids are
    indices into the official train (dev) or test set."""
    if pool not in ("native", "scarce"):
        raise ValueError(f"pool must be 'native' or 'scarce', got {pool!r}")
    train_set = datasets.CIFAR10(root, download=True, train=True)
    test_set = datasets.CIFAR10(root, download=True, train=False)
    y_all = np.asarray(train_set.targets)

    native_idx, scarce_idx, dev_idx = make_splits(
        y_all, target_class, n_target, split_seed=split_seed, draw_seed=draw_seed)
    train_idx = native_idx if pool == "native" else scarce_idx

    train_x, train_y, train_ids = _to_device(train_set.data[train_idx], y_all[train_idx], train_idx, device)
    if mean_std is None:
        mean, std = channel_stats(train_x)
    else:
        mean, std = (torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device).view(1, -1, 1, 1)
                     for v in mean_std)

    train = TrainStream(train_x, train_y, train_ids, mean, std, batch_size, num_updates, stream_seed)
    dev = EvalLoader(*_to_device(train_set.data[dev_idx], y_all[dev_idx], dev_idx, device), mean, std)
    test = EvalLoader(*_to_device(test_set.data, test_set.targets, np.arange(len(test_set.targets)), device),
                      mean, std)

    split = {"native_idx": native_idx, "scarce_idx": scarce_idx, "dev_idx": dev_idx,
             "train_idx": train_idx, "mean": mean.flatten().cpu().numpy(), "std": std.flatten().cpu().numpy()}
    counts = np.bincount(y_all[train_idx], minlength=10)
    print(f"{pool} pool: {len(train_idx)} images, per class {counts.tolist()} | dev {len(dev_idx)} | test {len(test.y)}")
    return train, dev, test, split
