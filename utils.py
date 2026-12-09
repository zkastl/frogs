import torch
import torch.nn.functional as F

def make_soft_targets(teacher_logits, temperature):
    """Ordinary KD targets: teacher softmax at temperature T.
    """
    return F.softmax(teacher_logits.detach() / temperature, dim=1)

def kd_loss(student_logits, soft_targets, labels, T=2.0, lam=0.5):

    ce = F.cross_entropy(student_logits, labels)
    log_q_s = F.log_softmax(student_logits / T, dim=1)

    kl = F.kl_div(log_q_s, soft_targets, reduction='batchmean')

    total = (1 - lam) * ce + lam * (T**2) * kl
    return total, ce.detach(), kl.detach()

if __name__ == '__main__':
    torch.manual_seed(0)

    s = torch.randn(4, 10)
    y = torch.randint(0, 10, (4,))

    # Check 1:
    loss, _, _ = kd_loss(s, make_soft_targets(s, 2.0), y, lam=0.0)
    print('Check 1:', torch.allclose(loss, F.cross_entropy(s, y)))

    # Check 2:
    _, _, kl = kd_loss(s, make_soft_targets(s, 2.0), y)
    print('Check 2:', kl.item())
