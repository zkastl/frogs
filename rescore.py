"""Re-score saved models on the development set in float32, without retraining.

    python rescore.py --pool scarce --seed 1

For runs scored before evaluation was float32: their old summary.json and dev_scores.npz are
kept as *_bf16_eval.* and replaced by float32 versions. Uses the normalization saved in
split.npz, so inputs match training exactly.
"""
import argparse
import json
from pathlib import Path

import torch

from dataloader import load_cifar10
from main import Config, provenance, saved_mean_std, score_dev
from model import ARCHITECTURES


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pool', choices=['scarce', 'native'], default='scarce')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--out', default='runs')
    args = p.parse_args()

    config = Config(seed=args.seed, pool=args.pool)
    seed_dir = Path(args.out) / args.pool / f"seed{args.seed}"
    mean_std = saved_mean_std(seed_dir)
    if mean_std is None:
        raise SystemExit(f"{seed_dir / 'split.npz'} not found")
    _, dev, _, _ = load_cifar10(config.DEVICE, args.pool, draw_seed=args.seed, stream_seed=args.seed, num_updates=1,
                                target_class=config.TARGET_CLASS, mean_std=mean_std)

    for run_dir in sorted(d for d in seed_dir.iterdir() if (d / "final.pt").exists()):
        old = json.loads((run_dir / "summary.json").read_text())
        if old.get('eval_precision') == 'float32':
            print(f"{run_dir.name}: already float32, skipped")
            continue
        (run_dir / "summary.json").rename(run_dir / "summary_bf16_eval.json")
        (run_dir / "dev_scores.npz").rename(run_dir / "dev_scores_bf16_eval.npz")

        model = ARCHITECTURES[old['arch']]()
        model.load_state_dict(torch.load(run_dir / "final.pt"))
        model.to(config.DEVICE)
        meta = {k: old[k] for k in ('arch', 'route', 'pool', 'seed', 'updates')}
        meta.update({
            'eval_precision': 'float32',
            'training_note': 'trained before provenance logging; student bf16 autocast'
                             + ('; teacher forward bf16 during KD' if 'kd' in old['route'] else ''),
            'rescored': provenance(config),
        })
        print(f"{run_dir.name}: bf16-eval frogs {old['tp']}/{old['n_pos']}, false alarms {old['fp']}")
        score_dev(model, dev, config, run_dir, meta)


if __name__ == "__main__":
    main()
