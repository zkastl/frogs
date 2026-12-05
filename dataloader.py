import numpy as np
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

def make_splits(targets, minority_class, ratio=50, n_dev_per_class=500,
                dev_seed=42, train_seed=0):
    """Balanced dev set (n_dev_per_class per class, fixed by dev_seed) +
    train set where `minority_class` is reduced to n_major/ratio examples."""
    y = np.asarray(targets)
    classes = np.unique(y)

    # Dev split: depends only on dev_seed
    dev_rng = np.random.default_rng(dev_seed)
    perms = {c: dev_rng.permutation(np.flatnonzero(y == c)) for c in classes}
    dev_idx = np.concatenate([perms[c][:n_dev_per_class] for c in classes])

    # Train pool: the remaining images, reshuffled by train_seed
    train_rng = np.random.default_rng(train_seed)
    pools = {c: train_rng.permutation(perms[c][n_dev_per_class:]) for c in classes}

    n_major = min(len(p) for p in pools.values())   # 4500
    n_minor = int(round(n_major / ratio))            # 90 for ratio=50
    train_counts = {int(c): (n_minor if c == minority_class else n_major) for c in classes}
    train_idx = np.concatenate([pools[c][:train_counts[int(c)]] for c in classes])
    return train_idx, dev_idx, train_counts

def Dataloader_cifar():

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()
    ])

    #transform = transforms.Compose([ transforms.ToTensor(), transforms.Normalize( mean = [0.5], std= [0.5])])

    root_input_dataset_dir =  "./data"
    train_dataset = datasets.CIFAR10( root_input_dataset_dir, download = True, train = True, transform = train_transform )
    test_dataset = datasets.CIFAR10( root_input_dataset_dir, download = True, train = False, transform = train_transform )

    # augment the cifar10 dataset with the dev work
    train_idx, dev_idx, train_counts = make_splits(train_dataset.targets, minority_class=6)
    idx = np.asarray(train_idx)
    train_dataset.data = train_dataset.data[idx]
    train_dataset.targets = [train_dataset.targets[i] for i in idx]

    print(len(train_dataset))
    train_dataset, val_dataset = random_split(train_dataset, [int(len(train_dataset)*0.8), int(len(train_dataset)*0.2)]) # only looking at dev for now

    print(f"Image shape of a random sample image : {train_dataset[0][0].numpy().shape}", end = "\n\n")
    print(f"Training Set Size : {len(train_dataset)}", end = "\n\n")
    print(f"Validation Set Size : {len(val_dataset)}", end = "\n\n")
    print(f"Test Set Size : {len(test_dataset)}")

    batch_size =32

    train_loader = DataLoader(train_dataset, batch_size= batch_size, shuffle =True)
    val_loader = DataLoader(val_dataset, batch_size = batch_size, shuffle = True)
    test_loader = DataLoader(test_dataset, batch_size = 1000, shuffle =True)

    return train_loader, val_loader, test_loader