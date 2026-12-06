import time
import torch
import torch.nn.functional as F
import torch.nn as nn
from collections import OrderedDict 

class LambdaLayer(nn.Module):
  def __init__(self, lambd):
    super(LambdaLayer, self).__init__()
    self.lambd = lambd

  def forward(self, x):
    return self.lambd(x)    

class BasicConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, option='A'):
        super(BasicConvBlock, self).__init__()

        self.features = nn.Sequential(OrderedDict([
            ('conv1', nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)),
            ('bn1', nn.BatchNorm2d(out_channels)),
            ('act1', nn.ReLU(inplace=True)),
            ('conv2', nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)),
            ('bn2', nn.BatchNorm2d(out_channels))
        ]))

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels:
            if option == 'A':

                pad_to_add = out_channels // 4
                self.shortcut = LambdaLayer(lambda x: F.pad(x[:, :, ::2, ::2], (0,0, 0,0, pad_to_add,pad_to_add, 0,0)))

            if option == 'B':
                self.shortcut = nn.Sequential(OrderedDict([
                    ('s_conv1', nn.Conv2d(in_channels, 2*out_channels, kernel_size=1, stride=stride, padding=0, bias=False)),
                    ('s_bn1', nn.BatchNorm2d(2*out_channels))
                ]))

    def forward(self, x):
        out = self.features(x)
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class Resnet(nn.Module):
    '''ResNet-56 architecture for CIFAR10 dataset with a shape of 32x32x3'''
    def __init__(self, block_type, num_blocks):
        super(Resnet, self).__init__()

        self.in_channels = 16

        self.conv0 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn0 = nn.BatchNorm2d(16)

        #num_bocks = value of n; here, it is 9 and 6n+2=56
        self.block1 = self.__build_layer(block_type, 16, num_blocks[0], starting_stride=1)
        self.block2 = self.__build_layer(block_type, 32 , num_blocks[1], starting_stride = 2)
        self.block3 = self.__build_layer(block_type, 64 , num_blocks[2], starting_stride = 2)

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.linear = nn.Linear(64, 10)

    def __build_layer(self, block_type, out_channels, num_blocks, starting_stride):
        
        # stride for the first layer is 2 as to decrease the mapping output size to compensate the calculation complexity bcoz of increase the number of channels
        stride_list_for_current_block = [starting_stride] + [1]*(num_blocks-1)
        ''' Above line will generate an array whose first element is starting_stride and it wil have (num_blocks-1) more elements each of value 1'''

        layers = []

        for stride in stride_list_for_current_block:
            layers.append(block_type(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
            # TODO possibly need to add a downsample here at the end of each block

        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn0(self.conv0(x)))
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.avgpool(out)
        out = out.view(out.size(0),-1)
        out = self.linear(out)

        return out

def ResNet56():
    return Resnet(block_type=BasicConvBlock, num_blocks=[9,9,9])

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

def train_model(model:nn.Module, num_epochs:int, optimizer:torch.optim.Optimizer, criterion, parameters, train_loader, val_loader):

  EPOCHS = num_epochs
  train_examples_num = len(train_loader.dataset)
  val_examples_num = len(val_loader.dataset)
  train_costs, val_costs = [], []
  fmt = memory_format(parameters)
  model.to(memory_format=fmt)
  on_cuda = parameters.DEVICE.type == "cuda"
  total_train_time = 0.0
  run_start = time.perf_counter()

  # training phase
  for epoch in range(EPOCHS):

    # accumulate on the GPU; .item() only once per epoch to avoid a sync every step
    train_running_loss = torch.zeros((), device=parameters.DEVICE)
    correct_train = torch.zeros((), device=parameters.DEVICE)

    model.train()
    if on_cuda:
      torch.cuda.reset_peak_memory_stats(parameters.DEVICE)
    epoch_start = time.perf_counter()

    for inputs, labels in train_loader:
      inputs, labels = inputs.to(parameters.DEVICE, memory_format=fmt) , labels.to(parameters.DEVICE)

      ''' for every mini-batch during the training phase we typically want to explicitly set the gradients to zero before starting to do backpropagation '''

      optimizer.zero_grad()
      with autocast(parameters):
        prediction = model(inputs)
        loss= criterion(prediction, labels)
      loss.backward()
      optimizer.step()



      # update the running correct
      correct_train += (prediction.detach().argmax(1) == labels).sum()

      '''
        Compute batch loss multiply each average batch loss with batch length the batch-length
        is input.size(0) which gives the number total images in each batch. Essentially I am 
        un-avereaging the previously calculated Loss
      '''
      train_running_loss += loss.detach()*inputs.size(0)

    train_epoch_loss = train_running_loss.item() / train_examples_num
    train_costs.append(train_epoch_loss)
    train_epoch_accuracy = correct_train.item() / train_examples_num
    train_time = time.perf_counter() - epoch_start
    total_train_time += train_time
    val_start = time.perf_counter()

    val_running_loss = torch.zeros((), device=parameters.DEVICE)
    correct_val = torch.zeros((), device=parameters.DEVICE)

    model.eval()
    with torch.no_grad():
      for inputs_labels in val_loader:
        inputs, labels = inputs_labels[0].to(parameters.DEVICE, memory_format=fmt) , inputs_labels[1].to(parameters.DEVICE)

        with autocast(parameters):
          prediction = model(inputs)
          loss= criterion(prediction, labels)

        correct_val += (prediction.argmax(1) == labels).sum()
        val_running_loss += loss*inputs.size(0)

    val_epoch_loss = val_running_loss.item() / val_examples_num
    val_costs.append(val_epoch_loss)
    val_epoch_accuracy = correct_val.item() / val_examples_num
    val_time = time.perf_counter() - val_start

    print(f"Epoch {epoch+1}/{EPOCHS}: train-loss = {train_epoch_loss:0.6f} | train-acc = {train_epoch_accuracy:0.6f} | val-loss = {val_epoch_loss:0.6f} | val-acc = {val_epoch_accuracy:0.6f}"
          + (f" | peak-mem = {torch.cuda.max_memory_allocated(parameters.DEVICE) / 2**20:.0f} MiB" if on_cuda else "")
          + f" | time = {train_time:.1f}s train + {val_time:.1f}s val")

    torch.save(model.state_dict(),f"./ResNet56_model/checkpoint_gpu_{epoch+1}")

  torch.save(model.state_dict(),f"./ResNet56_model/final_gpu")

  total_time = time.perf_counter() - run_start
  print(f"Training time: {total_train_time:.1f}s over {EPOCHS} epochs ({total_train_time / EPOCHS:.1f}s/epoch) | "
        f"total incl. validation and checkpoints: {total_time:.1f}s")

  return train_costs, val_costs