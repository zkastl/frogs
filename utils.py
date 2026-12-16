import hashlib

import numpy as np
import torch
import torch.nn.functional as F


def file_sha256(path):
    """SHA-256 of a file's bytes (checkpoint identity for provenance)."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check_teacher(summary, seed_dir):
    """For a run distilled from a teacher: the teacher file must still be the one it was trained with.
    Returns None for runs without a teacher; raises SystemExit on a mismatch or a missing record."""
    if 'kd' not in summary.get('route', ''):
        return None
    recorded = summary.get('teacher', {}).get('sha256')
    if recorded is None:
        raise SystemExit(f"{summary['route']} run has no recorded teacher hash (trained before hashes were kept)")
    current = file_sha256(seed_dir / 'resnet56_ce' / 'final.pt')
    if current != recorded:
        raise SystemExit(f"teacher changed since this student was trained: recorded {recorded[:12]}, now {current[:12]}")
    return recorded


def make_soft_targets(teacher_logits, temperature):
    """Ordinary KD targets: teacher softmax at temperature T."""
    return F.softmax(teacher_logits.detach() / temperature, dim=1)


def kd_loss(student_logits, soft_targets, labels, T=2.0, lam=0.5):
    """(1 - lam) CE(y, z_s) + lam T^2 KL(q_t || q_s). CE uses unscaled logits; KL is summed over
    classes and averaged over images ('batchmean'), not averaged again over the ten classes."""
    ce = F.cross_entropy(student_logits, labels)
    log_q_s = F.log_softmax(student_logits / T, dim=1)
    kl = F.kl_div(log_q_s, soft_targets, reduction='batchmean')
    total = (1 - lam) * ce + lam * (T**2) * kl
    return total, ce.detach(), kl.detach()


def class_weights(train_labels, num_classes=10):
    """w_k = N / (10 n_k) from training counts; all ones on a balanced pool."""
    counts = np.bincount(np.asarray(train_labels), minlength=num_classes)
    return torch.tensor(len(train_labels) / (num_classes * counts), dtype=torch.float32)


# ---- loss_fn(student_logits, labels, teacher_logits) -> (loss, parts) for model.train_model ----

def ce_route(student_logits, labels, teacher_logits=None):
    loss = F.cross_entropy(student_logits, labels)
    return loss, {}


def make_weighted_ce_route(weights):
    """Average of w_y * CE over the batch (divides by batch size, not by the sum of weights,
    which is what F.cross_entropy(weight=...) would do)."""
    def route(student_logits, labels, teacher_logits=None):
        per_image = F.cross_entropy(student_logits, labels, reduction='none')
        return (weights.to(labels.device)[labels] * per_image).mean(), {}
    return route


def make_kd_route(T=2.0, lam=0.5, target_fn=None):
    """Ordinary KD. target_fn(soft_targets, teacher_logits, labels) -> (soft_targets, logged parts)
    is the hook for the shuffled-KD control; it only changes the targets, never the CE or weights."""
    def route(student_logits, labels, teacher_logits):
        q_t = make_soft_targets(teacher_logits, T)
        extra = {}
        if target_fn is not None:
            q_t, extra = target_fn(q_t, teacher_logits, labels)
        loss, ce, kl = kd_loss(student_logits, q_t, labels, T=T, lam=lam)
        return loss, {'ce': ce, 'kl': kl, **extra}
    return route


# ---- shuffled-KD control (research plan, Sec. 03) ----

def within_class_cycle(labels, target_class, generator, identity=False):
    """src[i]: the image whose target score image i receives.

    Within each non-target class in the batch: shuffle the members, then rotate by one place,
    so every group of size >= 2 is a single cycle with no fixed points. Singletons and true
    target positives map to themselves. Runs on the device without a host sync."""
    B = labels.numel()
    pos = torch.arange(B, device=labels.device)
    if identity:
        return pos
    keys = torch.rand(B, device=labels.device, generator=generator)
    order = torch.argsort(labels.double() + keys.double())   # grouped by class, random within class
    lab = labels[order]
    starts = torch.ones(B, dtype=torch.bool, device=labels.device)
    starts[1:] = lab[1:] != lab[:-1]
    group_start = torch.cummax(torch.where(starts, pos, torch.zeros_like(pos)), 0).values
    ends = torch.ones(B, dtype=torch.bool, device=labels.device)
    ends[:-1] = starts[1:]
    succ = torch.where(ends, group_start, pos + 1)            # next member, wrapping to the group start
    src = torch.empty_like(pos)
    src[order] = order[succ]
    return torch.where(labels == target_class, pos, src)


def shuffle_target_scores(q_t, teacher_logits, labels, src, target_class, T=2.0):
    """q~_{i,c} = b_i = q_{src(i),c}; q~_{i,j} = (1 - b_i) q_{i,j} / (1 - a_i) for j != c, with the
    fraction computed as a softmax over the nine non-target teacher logits. Rows with src(i) = i
    (positives, singletons) are returned unchanged."""
    b = q_t[src, target_class]
    masked = teacher_logits.detach() / T
    masked = masked.masked_fill(
        torch.arange(q_t.size(1), device=q_t.device) == target_class, float('-inf'))
    q_new = (1 - b)[:, None] * F.softmax(masked, dim=1)
    q_new[:, target_class] = b
    moved = src != torch.arange(len(src), device=src.device)
    return torch.where(moved[:, None], q_new, q_t)


def make_shuffle_target_fn(target_class=6, T=2.0, seed=1, identity=False):
    """target_fn for make_kd_route. Its generator is dedicated (seeded separately from the
    stream and init seeds) so the batches, crops and flips stay identical to ordinary KD.
    Logs the fraction of eligible (true-negative) images whose target score changed and the
    mean absolute change over eligible images."""
    state = {}

    def target_fn(q_t, teacher_logits, labels):
        if 'gen' not in state:
            state['gen'] = torch.Generator(device=labels.device).manual_seed(seed + 2_000_003)
        src = within_class_cycle(labels, target_class, state['gen'], identity=identity)
        q_new = shuffle_target_scores(q_t, teacher_logits, labels, src, target_class, T)
        eligible = (labels != target_class).float()
        delta = (q_new[:, target_class] - q_t[:, target_class]).abs()
        n = eligible.sum().clamp_min(1)
        return q_new, {'shuffle_changed': ((delta > 0).float() * eligible).sum() / n,
                       'shuffle_abs_change': (delta * eligible).sum() / n}
    return target_fn


def check_shuffle(q_t, q_new, labels, target_class=6, atol=1e-6):
    """Invariants from the plan: rows sum to one, positive rows unchanged, the sorted target
    scores within each negative class unchanged, non-target proportions kept per image."""
    c = target_class
    out = {'row_sums': torch.allclose(q_new.sum(1), torch.ones_like(q_new[:, 0]), atol=atol),
           'positives_unchanged': torch.equal(q_new[labels == c], q_t[labels == c])}
    same_hist = True
    for k in labels.unique().tolist():
        if k == c:
            continue
        m = labels == k
        same_hist &= torch.equal(q_new[m, c].sort().values, q_t[m, c].sort().values)
    out['class_histograms_equal'] = same_hist
    others = torch.arange(q_t.size(1), device=q_t.device) != c
    p_old = q_t[:, others] / q_t[:, others].sum(1, keepdim=True)
    p_new = q_new[:, others] / q_new[:, others].sum(1, keepdim=True)
    out['proportions_kept'] = torch.allclose(p_old, p_new, atol=1e-4)
    return out


# ---- scores and development thresholds ----

def target_scores(logits, target_class=6):
    """Detector score: target component of the ten-class softmax at T = 1."""
    return F.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=1)[:, target_class].numpy()


def select_threshold(scores, is_positive, max_fp=45, step=None):
    """Lowest attainable cutoff with at most max_fp negatives at or above it (predict positive if
    score >= cutoff). Tied scores stay together. step=None means float scores (the next
    representable value above a score); step=1 for integer int8 output codes.

    Returns a dict with the cutoff, counts, the adjacent looser/stricter FP counts, and a
    reject_all flag when no score reaches the cutoff."""
    scores = np.asarray(scores)
    is_positive = np.asarray(is_positive, dtype=bool)
    neg, pos = scores[~is_positive], scores[is_positive]

    def above(v):
        return v + step if step is not None else np.nextafter(v, np.inf, dtype=scores.dtype)

    distinct_neg = np.unique(neg)[::-1]                      # descending
    fp_at = lambda t: int((neg >= t).sum())
    if len(neg) <= max_fp:
        cutoff = scores.min()
    else:
        cutoff = above(np.sort(neg)[::-1][max_fp])           # just above the (max_fp+1)-th largest negative
    # adjacent attainable cutoffs: looser includes the next negative tie group, stricter drops one more
    looser = distinct_neg[distinct_neg < cutoff]
    stricter = distinct_neg[distinct_neg >= cutoff]
    return {
        'cutoff': float(cutoff),
        'tp': int((pos >= cutoff).sum()), 'n_pos': len(pos),
        'fp': fp_at(cutoff), 'n_neg': len(neg),
        'fp_looser': fp_at(looser[0]) if len(looser) else None,
        'fp_stricter': fp_at(above(stricter[-1])) if len(stricter) else None,
        'reject_all': bool((scores >= cutoff).sum() == 0),
    }


if __name__ == '__main__':
    torch.manual_seed(0)

    s = torch.randn(4, 10)
    y = torch.randint(0, 10, (4,))

    # Check 1: lam = 0 recovers CE
    loss, _, _ = kd_loss(s, make_soft_targets(s, 2.0), y, lam=0.0)
    print('Check 1:', torch.allclose(loss, F.cross_entropy(s, y)))

    # Check 2: identical teacher and student gives zero KL
    _, _, kl = kd_loss(s, make_soft_targets(s, 2.0), y)
    print('Check 2:', abs(kl.item()) < 1e-6)

    # Check 3: weighted CE with unit weights equals CE
    loss, _ = make_weighted_ce_route(torch.ones(10))(s, y)
    print('Check 3:', torch.allclose(loss, F.cross_entropy(s, y)))

    # Check 4: threshold keeps ties together and allows at most 45 false alarms
    rng = np.random.default_rng(0)
    sc = np.round(rng.random(5000), 2).astype(np.float32)   # heavy ties
    lab = np.zeros(5000, bool); lab[:500] = True
    r = select_threshold(sc, lab)
    print('Check 4:', r['fp'] <= 45 and r['fp_looser'] > 45, r)

    # Check 5: shuffle invariants on a realistic batch (one singleton class, a few positives)
    labels = torch.randint(0, 9, (128,)); labels[labels == 6] = 7
    labels[labels == 9] = 8; labels[:3] = 6; labels[3] = 9      # class 9 is a singleton
    t_logits = torch.randn(128, 10) * 3
    q = make_soft_targets(t_logits, 2.0)
    src = within_class_cycle(labels, 6, torch.Generator().manual_seed(0))
    q_new = shuffle_target_scores(q, t_logits, labels, src, 6)
    ok = check_shuffle(q, q_new, labels)
    neg_groups = [(labels == k).sum().item() for k in range(10) if k != 6]
    no_fixed = bool((src[(labels != 6) & (labels != 9)] != torch.arange(128)[(labels != 6) & (labels != 9)]).all())
    print('Check 5:', all(ok.values()) and no_fixed and (labels[src] == labels).all().item(), ok, 'group sizes', neg_groups)

    # Check 6: identity permutation reproduces the ordinary KD loss exactly
    s = torch.randn(128, 10)
    plain = make_kd_route()(s, labels, t_logits)[0]
    ident = make_kd_route(target_fn=make_shuffle_target_fn(identity=True))(s, labels, t_logits)
    print('Check 6:', torch.equal(plain, ident[0]), 'changed', ident[1]['shuffle_changed'].item())
