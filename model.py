import contextlib
import time
import torch
import torch.nn.functional as F

from torch import nn
from collections import OrderedDict


class PadShortcut(nn.Module):
    '''Option A shortcut (He et al. 2016, Sec. 4.2): subsample by 2 and zero-pad the new channels.'''
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.extra = out_channels - in_channels

    def forward(self, x):
        x = x[:, :, ::2, ::2]
        return F.pad(x, (0, 0, 0, 0, self.extra // 2, self.extra - self.extra // 2))


class BasicConvBlock(nn.Module):
    '''Two 3x3 convolutions plus a shortcut.

    shortcut='A': original CIFAR ResNet (teacher): convs without bias, zero-padding shortcut.
    shortcut='B': MLCommons Tiny ResNet-8 (students): convs with bias, 1x1 conv shortcut with
                  bias and no batch norm, matching the reference student's parameter count.'''
    def __init__(self, in_channels, out_channels, stride=1, shortcut='A'):
        super().__init__()
        bias = shortcut == 'B'

        self.features = nn.Sequential(OrderedDict([
            ('conv1', nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=bias)),
            ('bn1', nn.BatchNorm2d(out_channels)),
            ('act1', nn.ReLU(inplace=True)),
            ('conv2', nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias)),
            ('bn2', nn.BatchNorm2d(out_channels))
        ]))

        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            if shortcut == 'A':
                self.shortcut = PadShortcut(in_channels, out_channels)
            elif shortcut == 'B':
                self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=True)
            else:
                raise ValueError(f"unknown shortcut {shortcut!r}")

    def forward(self, x):
        out = self.features(x)
        out = out + self.shortcut(x)
        return F.relu(out)


class Resnet(nn.Module):
    '''CIFAR ResNet: stride-1 3x3 stem (width channels[0]), no max pool, three stages that
    downsample at the entry to stages 2 and 3, global average pooling, ten-logit linear layer.'''
    def __init__(self, channels, num_blocks, shortcut='A', in_channels=3, num_classes=10):
        super().__init__()
        bias = shortcut == 'B'

        self.conv0 = nn.Conv2d(in_channels, channels[0], kernel_size=3, stride=1, padding=1, bias=bias)
        self.bn0 = nn.BatchNorm2d(channels[0])

        layers, width = [], channels[0]
        for stage, (out_channels, n) in enumerate(zip(channels, num_blocks)):
            blocks = []
            for b in range(n):
                stride = 2 if (stage > 0 and b == 0) else 1
                blocks.append(BasicConvBlock(width, out_channels, stride, shortcut))
                width = out_channels
            layers.append(nn.Sequential(*blocks))
        self.block1, self.block2, self.block3 = layers

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(channels[-1], num_classes)

    def forward(self, x):
        out = F.relu(self.bn0(self.conv0(x)))
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return self.linear(out)


def ResNet56(in_channels=3):
    '''Teacher, 853,018 parameters.'''
    return Resnet(channels=[16, 32, 64], num_blocks=[9, 9, 9], shortcut='A', in_channels=in_channels)

def ResNet8_Narrow(in_channels=3):
    '''Primary student, 20,026 parameters.'''
    return Resnet(channels=[8, 16, 32], num_blocks=[1, 1, 1], shortcut='B', in_channels=in_channels)

def ResNet8_Reference(in_channels=3):
    '''MLCommons Tiny reference width, 78,186 parameters.'''
    return Resnet(channels=[16, 32, 64], num_blocks=[1, 1, 1], shortcut='B', in_channels=in_channels)

ARCHITECTURES = {'resnet56': ResNet56, 'resnet8_narrow': ResNet8_Narrow, 'resnet8_reference': ResNet8_Reference}


def count_parameters(model):
  return sum(p.numel() for p in model.parameters())


def pick_amp_dtype(device):
  '''bf16 on GPUs with native support (compute capability >= 8.0: Ampere/Ada/Hopper, incl. Jetson Orin
  and RTX 30-series laptops), otherwise None = full fp32. Checks the capability directly because
  torch.cuda.is_bf16_supported() also returns True when bf16 is only (slowly) emulated.'''
  if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
    return torch.bfloat16
  return None

def autocast(parameters):
  '''Mixed-precision context from parameters.AMP_DTYPE (None disables it).'''
  dtype = parameters.AMP_DTYPE
  return torch.autocast(device_type=parameters.DEVICE.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None)

def memory_format(parameters):
  '''channels_last only pays off together with mixed precision; in fp32 it was much slower.'''
  return torch.channels_last if parameters.CHANNELS_LAST else torch.contiguous_format


@contextlib.contextmanager
def strict_fp32():
  '''True float32 inside the block: TF32 off for cuDNN convolutions and CUDA matmuls (cuDNN allows TF32
  by default on Ampere and newer). Used for evaluation and the KD teacher's forward pass only, so student
  training (bf16 autocast) is unchanged. The previous settings are restored on exit.'''
  prev = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
  torch.backends.cudnn.allow_tf32 = False
  torch.backends.cuda.matmul.allow_tf32 = False
  try:
    yield
  finally:
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = prev


def make_optimizer(model, parameters, num_updates):
  '''SGD, momentum .9, weight decay 1e-4; LR divided by ten at 50% and 75% of the updates.'''
  optimizer = torch.optim.SGD(model.parameters(), lr=parameters.LEARNING_RATE, momentum=0.9,
                              weight_decay=parameters.WEIGHT_DECAY)
  milestones = [num_updates // 2, (3 * num_updates) // 4]
  scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
  return optimizer, scheduler


@torch.no_grad()
def evaluate(model, loader, parameters):
  '''Returns (accuracy, logits [N,10] float32 on CPU, labels, image ids) in loader order.
  Always true float32 (no autocast, no TF32): these are the paired float reference scores.'''
  model.eval()
  logits, labels, ids = [], [], []
  for inputs, y, idx in loader:
    with strict_fp32():
      out = model(inputs)
    logits.append(out.float().cpu()); labels.append(y.cpu()); ids.append(idx.cpu())
  logits, labels, ids = torch.cat(logits), torch.cat(labels), torch.cat(ids)
  return (logits.argmax(1) == labels).float().mean().item(), logits, labels, ids


def train_model(model:nn.Module, train_stream, parameters, loss_fn, model_folder, dev_loader=None,
                teacher:nn.Module|None=None, log_every=None):
  '''Train for exactly len(train_stream) updates; the final checkpoint is kept, no selection.

  loss_fn(student_logits, labels, teacher_logits) -> (loss, logged components dict).
  If a teacher is given it is frozen, kept in eval mode, sees the same augmented batch, and
  runs in true float32 outside autocast (TF32 off, see strict_fp32).'''
  num_updates = len(train_stream)
  log_every = log_every or max(1, num_updates // 20)
  optimizer, scheduler = make_optimizer(model, parameters, num_updates)
  fmt = memory_format(parameters)
  model.to(memory_format=fmt)
  if teacher is not None:
    teacher.eval().to(memory_format=torch.contiguous_format)
    for p in teacher.parameters():
      p.requires_grad_(False)
  on_cuda = parameters.DEVICE.type == "cuda"
  if on_cuda:
    torch.cuda.reset_peak_memory_stats(parameters.DEVICE)

  running = {}
  history = []
  start = time.perf_counter()
  model.train()
  for step, (inputs, labels, _) in enumerate(train_stream, start=1):
    teacher_logits = None
    if teacher is not None:
      with torch.no_grad(), strict_fp32():
        teacher_logits = teacher(inputs)
    inputs = inputs.contiguous(memory_format=fmt)
    with autocast(parameters):
      student_logits = model(inputs)
    loss, parts = loss_fn(student_logits.float(), labels,
                          None if teacher_logits is None else teacher_logits.float())

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    scheduler.step()

    # accumulate on the device; .item() only when logging to avoid a sync every step
    for k, v in {'loss': loss.detach(), **parts}.items():
      running[k] = running.get(k, 0) + v

    if step % log_every == 0 or step == num_updates:
      n = log_every if step % log_every == 0 else num_updates % log_every
      row = {'step': step, 'lr': scheduler.get_last_lr()[0], **{k: (v / n).item() for k, v in running.items()}}
      running = {}
      if dev_loader is not None:
        row['dev_acc'] = evaluate(model, dev_loader, parameters)[0]
        model.train()
      history.append(row)
      mem = f" | peak-mem {torch.cuda.max_memory_allocated(parameters.DEVICE) / 2**20:.0f} MiB" if on_cuda else ""
      print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items())
            + mem + f" | {time.perf_counter() - start:.0f}s", flush=True)

  torch.save(model.state_dict(), f"{model_folder}/final.pt")
  print(f"Training time: {time.perf_counter() - start:.1f}s for {num_updates} updates")
  return history
