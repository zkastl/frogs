"""Re-score saved models on the development set in true float32 (TF32 off), without retraining.

    python rescore.py --pool scarce --seed 1

Runs whose summary.json is not already 'float32, TF32 off' are re-scored. The old summary.json and
dev_scores.npz are kept with a suffix naming how they were scored (_bf16_eval or _tf32_eval). The
new summary keeps the original training provenance, adds the weights hash, and records the rescoring
under 'rescored'. Uses the normalization saved in split.npz, so inputs match training exactly.
"""
import argparse
import json
from pathlib import Path

import torch

from dataloader import load_cifar10
from main import Config, provenance, saved_mean_std, score_dev
from model import ARCHITECTURES

CURRENT = 'float32, TF32 off'
# fields score_dev recomputes; everything else in the old summary is training provenance and is kept
SCORED = {'parameters', 'weights_sha256', 'dev_acc', 'cutoff', 'tp', 'n_pos', 'fp', 'n_neg',
          'fp_looser', 'fp_stricter', 'reject_all', 'eval_precision', 'rescored'}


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
        if old.get('eval_precision') == CURRENT:
            print(f"{run_dir.name}: already {CURRENT}, skipped")
            continue
        suffix = '_tf32_eval' if old.get('eval_precision') == 'float32' else '_bf16_eval'
        for name in ("summary", "dev_scores"):
            ext = ".json" if name == "summary" else ".npz"
            target = run_dir / f"{name}{suffix}{ext}"
            if target.exists():
                raise SystemExit(f"{target} already exists; refusing to overwrite an archived score file")
            (run_dir / f"{name}{ext}").rename(target)

        model = ARCHITECTURES[old['arch']]()
        model.load_state_dict(torch.load(run_dir / "final.pt"))
        model.to(config.DEVICE)
        meta = {k: v for k, v in old.items() if k not in SCORED}
        if 'git_commit' not in old:
            meta['training_note'] = ('trained before provenance logging; bf16 autocast'
                                     + ('; teacher forward bf16 during KD' if 'kd' in old['route'] else ''))
        elif 'kd' in old['route'] and 'teacher' not in old:
            meta['training_note'] = 'KD teacher forward used TF32 convolutions; teacher hash not recorded'
        meta.update({'eval_precision': CURRENT, 'previous_eval': f"{old.get('eval_precision', 'bf16')} ({suffix[1:]})",
                     'rescored': provenance(config)})
        print(f"{run_dir.name}: {suffix[1:]} frogs {old['tp']}/{old['n_pos']}, false alarms {old['fp']}")
        score_dev(model, dev, config, run_dir, meta)


if __name__ == "__main__":
    main()
