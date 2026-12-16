"""One fit per call. The first-meeting pilot (scarce pool, seed 1):

    python main.py --route ce --arch resnet56                # teacher
    python main.py --route ce --arch resnet8_narrow          # student A
    python main.py --route kd --arch resnet8_narrow          # student B (needs the teacher)
    python main.py --route shuffled_kd --arch resnet8_narrow # control: frog scores shuffled within class

Each fit writes to runs/<pool>/seed<seed>/<arch>_<route>/: final weights, training history and
development scores with image ids. The test set is never scored here.
"""
import argparse
import datetime
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch

from dataloader import load_cifar10, FROG, UPDATES_PER_NATIVE_EPOCH
from model import ARCHITECTURES, count_parameters, train_model, evaluate, pick_amp_dtype
from utils import (ce_route, make_kd_route, make_shuffle_target_fn, make_weighted_ce_route, class_weights,
                   target_scores, select_threshold, file_sha256)


class Config:
    def __init__(self, seed=1, pool='scarce', native_epochs=160):
        self.SEED = seed
        self.POOL = pool
        self.TARGET_CLASS = FROG
        self.BATCH_SIZE_TRAIN = 128
        self.LEARNING_RATE = 0.1
        self.WEIGHT_DECAY = 1e-4
        # same number of updates for both pools: 160 native-pool epochs' worth
        self.NUM_UPDATES = round(native_epochs * UPDATES_PER_NATIVE_EPOCH)
        self.KD_T = 2.0
        self.KD_LAMBDA = 0.5
        self.DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        # chosen from the hardware; override here (e.g. AMP_DTYPE = None for full fp32)
        self.AMP_DTYPE = pick_amp_dtype(self.DEVICE)
        self.CHANNELS_LAST = self.AMP_DTYPE is not None


def provenance(config):
    """What produced a run: device, library versions, precision settings and code version."""
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'],
                                    capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    on_cuda = config.DEVICE.type == 'cuda'
    return {
        'device': torch.cuda.get_device_name(config.DEVICE) if on_cuda else platform.processor() or 'cpu',
        'torch': torch.__version__, 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
        'python': platform.python_version(), 'platform': platform.platform(),
        # train_amp applies to whichever model this run trains (teacher fits included)
        'train_amp': str(config.AMP_DTYPE), 'channels_last': config.CHANNELS_LAST,
        'kd_teacher_forward_precision': 'float32, TF32 off', 'eval_precision': 'float32, TF32 off',
        'train_cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'git_commit': commit, 'git_dirty': dirty,
        'time': datetime.datetime.now().isoformat(timespec='seconds'),
    }


def score_dev(model, dev, config, run_dir, meta):
    """Float32 development scores with image ids, the 1% FPR threshold, and summary.json."""
    dev_acc, logits, labels, ids = evaluate(model, dev, config)
    scores = target_scores(logits, config.TARGET_CLASS)
    is_pos = (labels == config.TARGET_CLASS).numpy()
    np.savez(run_dir / "dev_scores.npz", image_id=ids.numpy(), label=labels.numpy(), logits=logits.numpy(), score=scores)
    thr = select_threshold(scores, is_pos, max_fp=45)
    summary = {**meta, 'parameters': count_parameters(model), 'weights_sha256': file_sha256(run_dir / "final.pt"),
               'dev_acc': dev_acc, **thr}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"dev: cutoff {thr['cutoff']:.6g} | frogs {thr['tp']}/{thr['n_pos']} | false alarms {thr['fp']}/{thr['n_neg']} "
          f"(looser {thr['fp_looser']}, stricter {thr['fp_stricter']}) | acc {dev_acc:.4f}")
    return summary


def saved_mean_std(seed_dir):
    path = seed_dir / "split.npz"
    if not path.exists():
        return None
    saved = np.load(path)
    return saved['mean'], saved['std']


def check_or_save_split(seed_dir, split):
    """Save the split on the first run of a pool and seed; afterwards require identical indices."""
    path = seed_dir / "split.npz"
    seed_dir.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        np.savez(path, **split)
        return
    saved = np.load(path)
    for k in ('native_idx', 'scarce_idx', 'dev_idx', 'train_idx'):
        if not np.array_equal(saved[k], split[k]):
            raise SystemExit(f"{path}: {k} differs from this run's split; refusing to mix splits")


def initial_weights(arch, seed_dir, seed):
    """Initial weights shared by every route of this architecture, pool and seed."""
    path = seed_dir / f"{arch}_init.pt"
    if not path.exists():
        torch.manual_seed(seed)
        torch.save(ARCHITECTURES[arch]().state_dict(), path)
    return torch.load(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--route', choices=['ce', 'kd', 'shuffled_kd', 'weighted_ce'], required=True)
    p.add_argument('--arch', choices=list(ARCHITECTURES), default='resnet8_narrow')
    p.add_argument('--pool', choices=['scarce', 'native'], default='scarce')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--native-epochs', type=float, default=160, help='training budget; lower only for smoke tests')
    p.add_argument('--out', default='runs')
    p.add_argument('--overwrite', action='store_true', help='replace a finished run')
    args = p.parse_args()

    config = Config(seed=args.seed, pool=args.pool, native_epochs=args.native_epochs)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    seed_dir = Path(args.out) / args.pool / f"seed{args.seed}"
    run_dir = seed_dir / f"{args.arch}_{args.route}"
    if (run_dir / "final.pt").exists() and not args.overwrite:
        raise SystemExit(f"{run_dir} already has a finished run; pass --overwrite to replace it")
    if args.overwrite and args.arch == 'resnet56' and (run_dir / "final.pt").exists():
        students = sorted(d.name for d in seed_dir.glob("*kd") if (d / "final.pt").exists())
        if students:
            print(f"warning: retraining the teacher makes these students stale: {', '.join(students)}")
    run_dir.mkdir(parents=True, exist_ok=True)

    # the same seed draws the scarce frogs and the minibatch order/augmentation for every route;
    # the first run of a pool and seed fixes split.npz, later runs reuse its normalization
    train, dev, _test, split = load_cifar10(config.DEVICE, args.pool, draw_seed=args.seed, stream_seed=args.seed,
                                            num_updates=config.NUM_UPDATES, batch_size=config.BATCH_SIZE_TRAIN,
                                            target_class=config.TARGET_CLASS, mean_std=saved_mean_std(seed_dir))
    check_or_save_split(seed_dir, split)

    model = ARCHITECTURES[args.arch]()
    model.load_state_dict(initial_weights(args.arch, seed_dir, args.seed))
    model.to(config.DEVICE)
    print(f"device {config.DEVICE} | amp {config.AMP_DTYPE} | {args.arch}: {count_parameters(model):,} parameters | "
          f"{config.NUM_UPDATES} updates")

    teacher, teacher_record = None, None
    if args.route == 'ce':
        loss_fn = ce_route
    elif args.route == 'weighted_ce':
        weights = class_weights(train.y.cpu().numpy())
        print("class weights:", np.round(weights.numpy(), 3).tolist())
        loss_fn = make_weighted_ce_route(weights)
    else:
        teacher_path = seed_dir / "resnet56_ce" / "final.pt"
        if not teacher_path.exists():
            raise SystemExit(f"train the teacher first: {teacher_path} not found")
        teacher = ARCHITECTURES['resnet56']()
        teacher.load_state_dict(torch.load(teacher_path))
        teacher.to(config.DEVICE)
        teacher_record = {'path': str(teacher_path), 'sha256': file_sha256(teacher_path)}
        teacher_summary = teacher_path.parent / "summary.json"
        if teacher_summary.exists():
            saved = json.loads(teacher_summary.read_text()).get('weights_sha256')
            if saved is not None and saved != teacher_record['sha256']:
                raise SystemExit(f"{teacher_path} does not match its summary.json hash; rescore or retrain the teacher")
        print(f"teacher {teacher_record['sha256'][:12]}")
        target_fn = None
        if args.route == 'shuffled_kd':
            target_fn = make_shuffle_target_fn(config.TARGET_CLASS, T=config.KD_T, seed=args.seed)
        loss_fn = make_kd_route(T=config.KD_T, lam=config.KD_LAMBDA, target_fn=target_fn)

    meta = {'arch': args.arch, 'route': args.route, 'pool': args.pool, 'seed': args.seed,
            'updates': config.NUM_UPDATES, **provenance(config)}
    if teacher_record is not None:
        meta['teacher'] = teacher_record
    history = train_model(model, train, config, loss_fn, run_dir, dev_loader=dev, teacher=teacher)
    (run_dir / "history.json").write_text(json.dumps(history, indent=1))
    score_dev(model, dev, config, run_dir, meta)


if __name__ == "__main__":
    main()
