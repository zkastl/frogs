"""Post-training int8 export of a student, int8 development scores, and the memory ledger.

Run where PyTorch has the qnnpack engine (Linux x86 host such as WSL, or the Orin Nano):

    python export_int8.py export --run runs/scarce/seed1/resnet8_narrow_ce
    python export_int8.py verify --run runs/scarce/seed1/resnet8_narrow_ce   # on the device

--score logit (default): the network ends at its int8 logits; the score is log-softmax of the ten dequantized
  logits (same ranking as softmax, much finer steps near a ~1% FPR cutoff). Files carry a _logit suffix.
--score softmax: the network ends in a quantized softmax; the score is the frog code (1/256 steps); unsuffixed files.
  Kept for comparison: at a ~1% FPR cutoff its codes are too coarse (cutoffs land on codes 2-9).

Export (research plan, Sec. 02, adapted to the Orin Nano CPU):
  * PyTorch FX post-training static quantization, qnnpack backend, default qnnpack qconfig.
  * The network's output (int8 logits, or the softmax) stays quantized; the device reads its codes
    (scale and zero point logged) and computes the frog score from them. Thresholds are chosen on
    these scores, ties kept together.
  * Calibration: a fixed, unaugmented subset of the seed's *scarce* training pool, shared by
    every student of that seed, so the 4,400 excluded frogs never reach the quantizer.
  * Input normalization stays a float preprocessing step with the training pool's mean/std.

Only torch and numpy are needed; CIFAR-10 is read from its python pickles.
"""
import argparse
import hashlib
import io
import json
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.fx.custom_config import PrepareCustomConfig
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx

from model import ARCHITECTURES, count_parameters
from utils import select_threshold, check_teacher

ENGINE = 'qnnpack'
CALIBRATION_SIZE = 1000
CALIBRATION_SEED = 20261215
LATENCY_WARMUP = 100
LATENCY_REPEATS = 2000


def load_cifar10_train(root):
    """Official training images as uint8 NHWC in torchvision's order (batches 1..5)."""
    xs, ys = [], []
    for k in range(1, 6):
        with open(Path(root) / 'cifar-10-batches-py' / f'data_batch_{k}', 'rb') as f:
            d = pickle.load(f, encoding='bytes')
        xs.append(d[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        ys.extend(d[b'labels'])
    return np.concatenate(xs), np.asarray(ys)


def normalize(images_nhwc, mean, std):
    x = torch.from_numpy(np.ascontiguousarray(images_nhwc)).permute(0, 3, 1, 2).float().div_(255)
    return (x - torch.as_tensor(mean).view(1, -1, 1, 1)) / torch.as_tensor(std).view(1, -1, 1, 1)


def calibration_ids(seed_dir, split):
    """Fixed per seed: drawn once from the scarce pool (training-only), saved, then reused."""
    path = seed_dir / 'calibration_ids.npy'
    if path.exists():
        return np.load(path)
    rng = np.random.default_rng(CALIBRATION_SEED)
    ids = np.sort(rng.choice(split['scarce_idx'], CALIBRATION_SIZE, replace=False))
    np.save(path, ids)
    return ids


class WithSoftmax(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        return self.softmax(self.model(x))


SCORES = {
    'softmax': {'suffix': '', 'what': 'softmax output code of the target class (uint8, steps of 1/256)'},
    'logit': {'suffix': '_logit',
              'what': 'log-softmax of the dequantized int8 logits, target class (float64, computed after the network)'},
}


def frog_scores(codes, scale, zero_point, target, score):
    """Deployed frog score from the network's output codes, plus the threshold step (1 for integer codes)."""
    if score == 'softmax':
        return codes[:, target].astype(np.int64), 1
    z = (codes.astype(np.float64) - zero_point) * scale
    m = z.max(1, keepdims=True)
    return z[:, target] - (m[:, 0] + np.log(np.exp(z - m).sum(1))), None


def frog_probability(scores, scale, zero_point, score):
    """The score as a probability, to compare with the float model's softmax score."""
    return (scores - zero_point) * scale if score == 'softmax' else np.exp(scores)


def run_codes(qmodel, x, batch=500):
    """uint8 softmax output codes and their quantization parameters."""
    codes, qparams = [], None
    with torch.no_grad():
        for k in range(0, len(x), batch):
            out = qmodel(x[k:k + batch])
            codes.append(out.int_repr().numpy())
            qparams = (float(out.q_scale()), int(out.q_zero_point()))
    return np.concatenate(codes), qparams


def memory_ledger(qmodel, packaged_bytes, example):
    """Weights (measured from the converted model), activations (bounded with hooks)."""
    weight_bytes = 0
    for t in qmodel.state_dict().values():
        if isinstance(t, torch.Tensor):
            weight_bytes += t.numel() * t.element_size()
        elif isinstance(t, tuple):          # packed linear params: (weight, bias)
            for u in t:
                if isinstance(u, torch.Tensor):
                    weight_bytes += u.numel() * u.element_size()

    sizes = []
    def hook(_m, _inp, out):
        if isinstance(out, torch.Tensor):
            sizes.append(out.numel() * out.element_size())
    leaves = [m for m in qmodel.modules() if len(list(m.children())) == 0]
    handles = [m.register_forward_hook(hook) for m in leaves]
    with torch.no_grad():
        qmodel(example[:1])
    for h in handles:
        h.remove()
    input_bytes = example[:1].numel() * 4                   # float input before quantize
    return {
        'packaged_model_bytes': {'value': packaged_bytes, 'status': 'measured', 'what': 'TorchScript file'},
        'weights_and_qparams_bytes': {'value': weight_bytes, 'status': 'measured',
                                      'what': 'int8 weights, float32 biases and scales in the converted model'},
        'largest_activation_bytes': {'value': max(sizes), 'status': 'measured', 'what': 'largest module output, batch 1'},
        'activation_bytes_bound': {'value': sum(sizes), 'status': 'bounded',
                                   'what': 'sum of all module outputs, batch 1 (upper bound on live activations)'},
        'input_buffer_bytes': {'value': input_bytes, 'status': 'measured', 'what': 'float32 normalized input, batch 1'},
        'note': 'module-level hooks see quantized module outputs; functional ops (add/relu) reuse sizes '
                'already counted. Process memory is reported separately and is dominated by the PyTorch runtime.',
    }


def process_peak_rss_mib():
    import resource                                         # POSIX only
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / 1024, 1) if sys.platform != 'darwin' else round(peak / 2**20, 1)


def environment():
    return {'torch': torch.__version__, 'numpy': np.__version__, 'python': platform.python_version(),
            'machine': platform.machine(), 'platform': platform.platform(), 'engine': ENGINE,
            'threads': torch.get_num_threads()}


def load_inputs(run_dir, data_root):
    seed_dir = run_dir.parent
    split = dict(np.load(seed_dir / 'split.npz'))
    summary = json.loads((run_dir / 'summary.json').read_text())
    images, labels = load_cifar10_train(data_root)
    calib = calibration_ids(seed_dir, split)
    assert np.isin(calib, split['scarce_idx']).all() and not np.isin(calib, split['dev_idx']).any()
    dev_ids = split['dev_idx']
    float_dev = np.load(run_dir / 'dev_scores.npz')
    assert np.array_equal(float_dev['image_id'], dev_ids) and np.array_equal(float_dev['label'], labels[dev_ids])
    return split, summary, images, labels, calib, dev_ids, float_dev


def export(args):
    torch.backends.quantized.engine = ENGINE
    run_dir = Path(args.run)
    split, summary, images, labels, calib, dev_ids, float_dev = load_inputs(run_dir, args.data)
    teacher_sha256 = check_teacher(summary, run_dir.parent)   # refuses a student whose teacher has changed
    target = 6 if 'target_class' not in summary else summary['target_class']
    mean, std = split['mean'], split['std']

    score, suffix = args.score, SCORES[args.score]['suffix']

    base = ARCHITECTURES[summary['arch']]()
    base.load_state_dict(torch.load(run_dir / 'final.pt', map_location='cpu'))
    model = (WithSoftmax(base) if score == 'softmax' else base).eval()

    x_cal = normalize(images[calib], mean, std)
    x_dev = normalize(images[dev_ids], mean, std)

    qconfig_mapping = get_default_qconfig_mapping(ENGINE)
    # keep the network output (softmax or logits) quantized: the device reads its integer codes
    prepare_config = PrepareCustomConfig().set_output_quantized_indexes([0])
    prepared = prepare_fx(model, qconfig_mapping, example_inputs=(x_cal[:1],),
                          prepare_custom_config=prepare_config)
    with torch.no_grad():
        for k in range(0, len(x_cal), 250):
            prepared(x_cal[k:k + 250])
    qmodel = convert_fx(prepared).eval()

    scripted = torch.jit.trace(qmodel, x_dev[:1])
    scripted = torch.jit.freeze(scripted)
    buf = io.BytesIO(); torch.jit.save(scripted, buf)
    packaged = buf.getvalue()
    (run_dir / f'int8{suffix}_model.pt').write_bytes(packaged)

    start = time.perf_counter()
    codes, (scale, zero_point) = run_codes(scripted, x_dev)
    seconds = time.perf_counter() - start
    eager_codes, _ = run_codes(qmodel, x_dev)
    assert np.array_equal(codes, eager_codes), 'TorchScript package disagrees with the converted model'

    y = labels[dev_ids]
    scores, step = frog_scores(codes, scale, zero_point, target, score)
    thr = select_threshold(scores, y == target, max_fp=45, step=step)
    score_key = 'score_code' if score == 'softmax' else 'score'
    np.savez(run_dir / f'dev_scores_int8{suffix}.npz', image_id=dev_ids, label=y, codes=codes,
             **{score_key: scores}, scale=scale, zero_point=zero_point)

    float_scores = float_dev['score']
    float_argmax = float_dev['logits'].argmax(1)
    int8_argmax = codes.argmax(1)
    neg = y != target
    extra = {}
    if score == 'softmax':
        extra = {'threshold_code': thr['cutoff'], 'negatives_at_code_zero': int((scores[neg] == 0).sum())}
    else:
        logit_codes = codes[:, target].astype(np.int64)    # integer-only alternative: frog logit code alone
        t = select_threshold(logit_codes, y == target, max_fp=45, step=1)
        extra = {'alternative_target_logit_code': {
            'what': 'target logit code alone (integer; ranks differently from softmax)',
            'threshold_code': t['cutoff'], **{k: v for k, v in t.items() if k != 'cutoff'},
            'distinct_codes_on_negatives': int(len(np.unique(logit_codes[neg])))}}
    result = {
        'arch': summary['arch'], 'route': summary['route'], 'pool': summary['pool'], 'seed': summary['seed'],
        'score': score, 'parameters': count_parameters(base),
        'float_weights_sha256': summary.get('weights_sha256'), 'teacher_sha256': teacher_sha256,
        'quantization': {'method': 'FX post-training static', 'engine': ENGINE,
                         'qconfig': 'get_default_qconfig_mapping("qnnpack")',
                         'calibration_images': int(len(calib)),
                         'calibration_ids_sha256': hashlib.sha256(calib.tobytes()).hexdigest()[:16],
                         'calibration_source': 'scarce pool of this seed, unaugmented',
                         'output_scale': scale, 'output_zero_point': zero_point,
                         'score': f"{SCORES[score]['what']}; class {target}"},
        'threshold': thr['cutoff'], **{k: v for k, v in thr.items() if k != 'cutoff'}, **extra,
        'distinct_scores_on_negatives': int(len(np.unique(scores[neg]))),
        'float_vs_int8': {'argmax_agreement': float((float_argmax == int8_argmax).mean()),
                          'mean_abs_probability_difference':
                              float(np.abs(frog_probability(scores, scale, zero_point, score) - float_scores).mean()),
                          'decision_agreement_at_own_thresholds':
                              float(((float_scores >= summary['cutoff']) == (scores >= thr['cutoff'])).mean()),
                          'float_tp': summary['tp'], 'float_fp': summary['fp']},
        'memory': memory_ledger(qmodel, len(packaged), x_dev),
        'host_process_peak_rss_mib': process_peak_rss_mib(),
        'host_dev_seconds': round(seconds, 3),
        'environment': environment(),
    }
    (run_dir / f'summary_int8{suffix}.json').write_text(json.dumps(result, indent=1))
    print(f"{run_dir} [{score}]: cutoff {thr['cutoff']:.6g} (scale {scale:.6g}, zp {zero_point}) | "
          f"frogs {thr['tp']}/{thr['n_pos']} | false alarms {thr['fp']}/{thr['n_neg']} "
          f"(looser {thr['fp_looser']}, stricter {thr['fp_stricter']}) | float was {summary['tp']}/{summary['fp']} | "
          f"package {len(packaged):,} B")


def _percentiles_ms(ns):
    ms = np.asarray(ns, dtype=np.float64) / 1e6
    return {'median': round(float(np.median(ms)), 4), 'p90': round(float(np.percentile(ms, 90)), 4),
            'p99': round(float(np.percentile(ms, 99)), 4), 'mean': round(float(ms.mean()), 4),
            'min': round(float(ms.min()), 4), 'max': round(float(ms.max()), 4)}


def measure_latency(scripted, images_nhwc, mean, std, target, score='softmax',
                    warmup=LATENCY_WARMUP, repeats=LATENCY_REPEATS):
    """Batch-1 latency, the deployed case: one camera frame at a time.

    model_only: forward pass on an already-normalized float input (quantize -> int8 network -> output codes).
    end_to_end: uint8 HWC image -> float normalization -> forward pass -> frog score, as deployed
    (softmax: the target code; logit: log-softmax of the dequantized logits, target entry).
    Images cycle through the development set; each timing is a single call (perf_counter_ns).
    """
    n = len(images_nhwc)
    mean_t = torch.as_tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
    std_t = torch.as_tensor(std, dtype=torch.float32).view(1, -1, 1, 1)
    x_norm = normalize(images_nhwc[:min(n, repeats)], mean, std)
    model_ns, e2e_ns = [], []
    with torch.no_grad():
        for k in range(warmup):
            scripted(x_norm[k % len(x_norm)][None])
        for k in range(repeats):
            x = x_norm[k % len(x_norm)][None]
            t0 = time.perf_counter_ns()
            scripted(x)
            model_ns.append(time.perf_counter_ns() - t0)
        for k in range(repeats):
            img = images_nhwc[k % n]
            t0 = time.perf_counter_ns()
            x = torch.from_numpy(img).permute(2, 0, 1)[None].float().div_(255).sub_(mean_t).div_(std_t)
            out = scripted(x)
            if score == 'softmax':
                int(out.int_repr()[0, target])
            else:
                float(torch.log_softmax(out.dequantize().double(), dim=1)[0, target])
            e2e_ns.append(time.perf_counter_ns() - t0)
    return {'batch': 1, 'warmup_calls': warmup, 'timed_calls': repeats, 'threads': torch.get_num_threads(),
            'model_only_ms': _percentiles_ms(model_ns), 'end_to_end_ms': _percentiles_ms(e2e_ns),
            'throughput_images_per_s_batch1': round(1e9 / float(np.median(model_ns)), 1)}


def power_state():
    """Best effort: Jetson power mode and CPU governor; None where unavailable (e.g. on a host)."""
    import subprocess
    state = {}
    try:
        out = subprocess.run(['nvpmodel', '-q'], capture_output=True, text=True, timeout=5)
        state['nvpmodel'] = out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        state['nvpmodel'] = None
    try:
        state['cpu0_governor'] = Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor').read_text().strip()
    except OSError:
        state['cpu0_governor'] = None
    return state


def verify(args):
    """On the device: the packaged model must reproduce the host's int8 codes and decisions, then time it."""
    torch.backends.quantized.engine = ENGINE
    if args.threads:
        torch.set_num_threads(args.threads)
    run_dir = Path(args.run)
    split, summary, images, _labels, _calib, dev_ids, _ = load_inputs(run_dir, args.data)
    score, suffix = args.score, SCORES[args.score]['suffix']
    host = np.load(run_dir / f'dev_scores_int8{suffix}.npz')
    host_summary = json.loads((run_dir / f'summary_int8{suffix}.json').read_text())
    scripted = torch.jit.load(str(run_dir / f'int8{suffix}_model.pt'))
    x_dev = normalize(images[dev_ids], split['mean'], split['std'])
    start = time.perf_counter()
    codes, (scale, zp) = run_codes(scripted, x_dev)
    seconds = time.perf_counter() - start
    cutoff = host_summary.get('threshold', host_summary.get('threshold_code'))
    target = 6 if 'target_class' not in summary else summary['target_class']
    device_scores, _ = frog_scores(codes, scale, zp, target, score)
    host_scores = host['score_code'] if score == 'softmax' else host['score']
    same_codes = int((codes == host['codes']).all(1).sum())
    same_decisions = int(((device_scores >= cutoff) == (host_scores >= cutoff)).sum())
    report = {'score': score, 'images': int(len(dev_ids)), 'identical_code_rows': same_codes,
              'identical_decisions': same_decisions,
              'max_code_difference': int(np.abs(codes.astype(int) - host['codes'].astype(int)).max()),
              'max_score_difference': float(np.abs(device_scores.astype(np.float64) - host_scores).max()),
              'scale_zero_point_match': bool(np.isclose(scale, float(host['scale'])) and zp == int(host['zero_point'])),
              'device_dev_seconds_batch500': round(seconds, 3),
              'latency': measure_latency(scripted, images[dev_ids], split['mean'], split['std'], target, score),
              'device_process_peak_rss_mib': process_peak_rss_mib(),
              'power_state': power_state(), 'environment': environment()}
    (run_dir / f"verify_int8{suffix}_{platform.machine()}_t{torch.get_num_threads()}.json").write_text(
        json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['export', 'verify'])
    p.add_argument('--run', required=True, nargs='+', help='run directories (with final.pt and summary.json)')
    p.add_argument('--data', default='./data')
    p.add_argument('--threads', type=int, default=0, help='verify: CPU threads for inference (0 = PyTorch default)')
    p.add_argument('--score', choices=list(SCORES), default='logit',
                   help='frog score: log-softmax of the int8 logits (default) or the softmax output code')
    args = p.parse_args()
    if ENGINE not in torch.backends.quantized.supported_engines:
        raise SystemExit(f"this PyTorch build lacks the {ENGINE} engine "
                         f"(has {torch.backends.quantized.supported_engines}); run under Linux or on the device")
    for run in args.run:
        (export if args.mode == 'export' else verify)(argparse.Namespace(run=run, data=args.data, threads=args.threads,
                                                                       score=args.score))


if __name__ == '__main__':
    main()
