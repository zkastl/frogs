"""Post-training int8 export of a student, int8 development scores, and the memory ledger.

Run where PyTorch has the qnnpack engine (Linux x86 host such as WSL, or the Orin Nano):

    python export_int8.py export --run runs/scarce/seed1/resnet8_narrow_ce
    python export_int8.py verify --run runs/scarce/seed1/resnet8_narrow_ce   # on the device

Export (research plan, Sec. 02, adapted to the Orin Nano CPU):
  * PyTorch FX post-training static quantization, qnnpack backend, default qnnpack qconfig.
  * The ten-class softmax is part of the exported model; the score is the target component of
    its quantized output code (scale and zero point logged). Thresholds are chosen on these
    integer codes, ties kept together.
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

    model = ARCHITECTURES[summary['arch']]()
    model.load_state_dict(torch.load(run_dir / 'final.pt', map_location='cpu'))
    model = WithSoftmax(model).eval()

    x_cal = normalize(images[calib], mean, std)
    x_dev = normalize(images[dev_ids], mean, std)

    qconfig_mapping = get_default_qconfig_mapping(ENGINE)
    # keep the softmax output quantized: the deployed score is its integer code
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
    (run_dir / 'int8_model.pt').write_bytes(packaged)

    start = time.perf_counter()
    codes, (scale, zero_point) = run_codes(scripted, x_dev)
    seconds = time.perf_counter() - start
    eager_codes, _ = run_codes(qmodel, x_dev)
    assert np.array_equal(codes, eager_codes), 'TorchScript package disagrees with the converted model'

    y = labels[dev_ids]
    score_codes = codes[:, target].astype(np.int64)
    thr = select_threshold(score_codes, y == target, max_fp=45, step=1)
    np.savez(run_dir / 'dev_scores_int8.npz', image_id=dev_ids, label=y, codes=codes,
             score_code=score_codes, scale=scale, zero_point=zero_point)

    float_scores = float_dev['score']
    float_argmax = float_dev['logits'].argmax(1)
    int8_argmax = codes.argmax(1)
    neg = y != target
    result = {
        'arch': summary['arch'], 'route': summary['route'], 'pool': summary['pool'], 'seed': summary['seed'],
        'parameters': count_parameters(model.model),
        'float_weights_sha256': summary.get('weights_sha256'), 'teacher_sha256': teacher_sha256,
        'quantization': {'method': 'FX post-training static', 'engine': ENGINE,
                         'qconfig': 'get_default_qconfig_mapping("qnnpack")',
                         'calibration_images': int(len(calib)),
                         'calibration_ids_sha256': hashlib.sha256(calib.tobytes()).hexdigest()[:16],
                         'calibration_source': 'scarce pool of this seed, unaugmented',
                         'output_scale': scale, 'output_zero_point': zero_point,
                         'score': f'softmax output code of class {target}'},
        'threshold_code': thr['cutoff'], **{k: v for k, v in thr.items() if k != 'cutoff'},
        'distinct_score_codes_on_negatives': int(len(np.unique(score_codes[neg]))),
        'negatives_at_code_zero': int((score_codes[neg] == 0).sum()),
        'float_vs_int8': {'argmax_agreement': float((float_argmax == int8_argmax).mean()),
                          'mean_abs_score_difference': float(np.abs((score_codes - zero_point) * scale - float_scores).mean()),
                          'decision_agreement_at_own_thresholds':
                              float(((float_scores >= summary['cutoff']) == (score_codes >= thr['cutoff'])).mean()),
                          'float_tp': summary['tp'], 'float_fp': summary['fp']},
        'memory': memory_ledger(qmodel, len(packaged), x_dev),
        'host_process_peak_rss_mib': process_peak_rss_mib(),
        'host_dev_seconds': round(seconds, 3),
        'environment': environment(),
    }
    (run_dir / 'summary_int8.json').write_text(json.dumps(result, indent=1))
    print(f"{run_dir}: int8 code cutoff {thr['cutoff']:.0f} (scale {scale:.6g}, zp {zero_point}) | "
          f"frogs {thr['tp']}/{thr['n_pos']} | false alarms {thr['fp']}/{thr['n_neg']} "
          f"(looser {thr['fp_looser']}, stricter {thr['fp_stricter']}) | float was {summary['tp']}/{summary['fp']} | "
          f"package {len(packaged):,} B")


def _percentiles_ms(ns):
    ms = np.asarray(ns, dtype=np.float64) / 1e6
    return {'median': round(float(np.median(ms)), 4), 'p90': round(float(np.percentile(ms, 90)), 4),
            'p99': round(float(np.percentile(ms, 99)), 4), 'mean': round(float(ms.mean()), 4),
            'min': round(float(ms.min()), 4), 'max': round(float(ms.max()), 4)}


def measure_latency(scripted, images_nhwc, mean, std, target, warmup=LATENCY_WARMUP, repeats=LATENCY_REPEATS):
    """Batch-1 latency, the deployed case: one camera frame at a time.

    model_only: forward pass on an already-normalized float input (quantize -> int8 network -> softmax code).
    end_to_end: uint8 HWC image -> float normalization -> forward pass -> frog code, as deployed.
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
            int(scripted(x).int_repr()[0, target])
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
    split, summary, images, labels, _calib, dev_ids, _ = load_inputs(run_dir, args.data)
    host = np.load(run_dir / 'dev_scores_int8.npz')
    host_summary = json.loads((run_dir / 'summary_int8.json').read_text())
    scripted = torch.jit.load(str(run_dir / 'int8_model.pt'))
    x_dev = normalize(images[dev_ids], split['mean'], split['std'])
    start = time.perf_counter()
    codes, (scale, zp) = run_codes(scripted, x_dev)
    seconds = time.perf_counter() - start
    cutoff = host_summary['threshold_code']
    target = 6 if 'target_class' not in summary else summary['target_class']
    same_codes = int((codes == host['codes']).all(1).sum())
    same_decisions = int(((codes[:, target] >= cutoff) == (host['score_code'] >= cutoff)).sum())
    report = {'images': int(len(dev_ids)), 'identical_code_rows': same_codes, 'identical_decisions': same_decisions,
              'max_code_difference': int(np.abs(codes.astype(int) - host['codes'].astype(int)).max()),
              'scale_zero_point_match': bool(np.isclose(scale, float(host['scale'])) and zp == int(host['zero_point'])),
              'device_dev_seconds_batch500': round(seconds, 3),
              'latency': measure_latency(scripted, images[dev_ids], split['mean'], split['std'], target),
              'device_process_peak_rss_mib': process_peak_rss_mib(),
              'power_state': power_state(), 'environment': environment()}
    (run_dir / f"verify_int8_{platform.machine()}_t{torch.get_num_threads()}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['export', 'verify'])
    p.add_argument('--run', required=True, nargs='+', help='run directories (with final.pt and summary.json)')
    p.add_argument('--data', default='./data')
    p.add_argument('--threads', type=int, default=0, help='verify: CPU threads for inference (0 = PyTorch default)')
    args = p.parse_args()
    if ENGINE not in torch.backends.quantized.supported_engines:
        raise SystemExit(f"this PyTorch build lacks the {ENGINE} engine "
                         f"(has {torch.backends.quantized.supported_engines}); run under Linux or on the device")
    for run in args.run:
        (export if args.mode == 'export' else verify)(argparse.Namespace(run=run, data=args.data, threads=args.threads))


if __name__ == '__main__':
    main()
