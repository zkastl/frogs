import numpy as np
import torch
import torch.nn.functional as F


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
    """Ordinary KD. target_fn(soft_targets, teacher_logits, labels) -> soft_targets is the hook
    for the shuffled-KD control; it must only change the targets, never the CE or weights."""
    def route(student_logits, labels, teacher_logits):
        q_t = make_soft_targets(teacher_logits, T)
        if target_fn is not None:
            q_t = target_fn(q_t, teacher_logits, labels)
        loss, ce, kl = kd_loss(student_logits, q_t, labels, T=T, lam=lam)
        return loss, {'ce': ce, 'kl': kl}
    return route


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
