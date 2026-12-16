"""Verify the shuffled-KD control on real teacher outputs before the grid (research plan, Sec. 03).

    python check_shuffle.py --pool scarce --seed 1 --batches 200

Uses the saved teacher for that pool and seed on the same training stream the students see.
Checks, on every batch: rows sum to one, target-positive rows unchanged, sorted target scores
within each negative class unchanged, non-target proportions kept, labels preserved by the
permutation, and an identity permutation giving exactly the ordinary KD loss. Reports the
fraction of eligible images whose target score changed and the mean absolute change.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from dataloader import load_cifar10, FROG
from model import ARCHITECTURES, autocast, strict_fp32
from main import Config, saved_mean_std
from utils import (make_soft_targets, make_kd_route, make_shuffle_target_fn, within_class_cycle,
                   shuffle_target_scores, check_shuffle, file_sha256)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pool', choices=['scarce', 'native'], default='scarce')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--batches', type=int, default=200)
    p.add_argument('--out', default='runs')
    args = p.parse_args()

    config = Config(seed=args.seed, pool=args.pool)
    c, T = config.TARGET_CLASS, config.KD_T
    seed_dir = Path(args.out) / args.pool / f"seed{args.seed}"
    mean_std = saved_mean_std(seed_dir)
    if mean_std is None:
        raise SystemExit(f"{seed_dir / 'split.npz'} not found")
    # the saved normalization, so inputs match the students' training stream exactly
    train, _, _, _ = load_cifar10(config.DEVICE, args.pool, draw_seed=args.seed, stream_seed=args.seed,
                                  num_updates=args.batches, batch_size=config.BATCH_SIZE_TRAIN, target_class=c,
                                  mean_std=mean_std)
    teacher_path = seed_dir / "resnet56_ce" / "final.pt"
    teacher = ARCHITECTURES['resnet56']()
    teacher.load_state_dict(torch.load(teacher_path))
    teacher.to(config.DEVICE).eval()
    student = ARCHITECTURES['resnet8_narrow']().to(config.DEVICE).eval()

    gen = torch.Generator(device=config.DEVICE).manual_seed(args.seed + 2_000_003)
    plain_route = make_kd_route(T=T, lam=config.KD_LAMBDA)
    ident_route = make_kd_route(T=T, lam=config.KD_LAMBDA, target_fn=make_shuffle_target_fn(c, T, identity=True))
    failures, changed, abs_change, rel_change, eligible, fixed_points = {}, 0, 0.0, [], 0, 0

    with torch.no_grad():
        for inputs, labels, _ in train:
            with strict_fp32():
                t_logits = teacher(inputs)                 # true float32, as in training
            with autocast(config):
                s_logits = student(inputs).float()
            q = make_soft_targets(t_logits, T)
            src = within_class_cycle(labels, c, gen)
            q_new = shuffle_target_scores(q, t_logits, labels, src, c, T)

            checks = check_shuffle(q, q_new, labels, c)
            checks['labels_preserved'] = torch.equal(labels[src], labels)
            sizes = torch.bincount(labels, minlength=10)
            in_group = (labels != c) & (sizes[labels] >= 2)
            fixed_points += int((src[in_group] == torch.arange(len(src), device=src.device)[in_group]).sum())
            checks['identity_matches_kd'] = torch.equal(plain_route(s_logits, labels, t_logits)[0],
                                                        ident_route(s_logits, labels, t_logits)[0])
            for k, ok in checks.items():
                failures[k] = failures.get(k, 0) + (not ok)

            neg = labels != c
            a, b = q[neg, c], q_new[neg, c]
            changed += int((a != b).sum()); eligible += int(neg.sum())
            abs_change += float((a - b).abs().sum())
            rel_change.append(((a - b).abs() / a.clamp_min(1e-12)).cpu())

    rel = torch.cat(rel_change).numpy()
    print(f"{args.batches} batches of {config.BATCH_SIZE_TRAIN}, pool {args.pool}, seed {args.seed}, "
          f"teacher {file_sha256(teacher_path)[:12]}")
    for k, n in failures.items():
        print(f"  {k:22s} {'ok' if n == 0 else f'FAILED in {n} batches'}")
    print(f"  {'no fixed points':22s} {'ok' if fixed_points == 0 else f'FAILED ({fixed_points})'}")
    print(f"eligible negatives: {eligible} | target score changed: {changed / eligible:.4f} | "
          f"mean |change| {abs_change / eligible:.3g}")
    print("relative change |b-a|/a percentiles (10/50/90):", np.round(np.percentile(rel, [10, 50, 90]), 3).tolist())


if __name__ == "__main__":
    main()
