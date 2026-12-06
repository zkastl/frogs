import torch
import torch.optim as optim

from model import *
from dataloader2 import Dataloader_cifar_gpu

class Config:
    def __init__(self):
        self.SEED = 1
        # unbalancing: 500/class val set removed first, then MINORITY_CLASS cut to N_MINORITY images
        self.MINORITY_CLASS = 6
        self.N_MINORITY = 100
        self.N_VAL_PER_CLASS = 500
        self.BATCH_SIZE_TRAIN = 512
        self.BATCH_SIZE_VAL = 1024
        self.EPOCHS = 15
        self.LEARNING_RATE = 0.002  # scaled up for the larger batch size
        self.DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        
        # chosen from the hardware; override here (e.g. AMP_DTYPE = None for full fp32)
        self.AMP_DTYPE = pick_amp_dtype(self.DEVICE)
        self.CHANNELS_LAST = self.AMP_DTYPE is not None

if __name__ == "__main__":
    config = Config()
    print(f"device: {config.DEVICE} | mixed precision: {config.AMP_DTYPE} | channels_last: {config.CHANNELS_LAST}")
    model = ResNet56().to(config.DEVICE)
    criterion = nn.CrossEntropyLoss()
    #optimizer = optim.SGD(model.parameters(), lr=config.LEARNING_RATE)
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    train_loader, val_loader, test_loader = Dataloader_cifar_gpu(config.DEVICE, batch_size=config.BATCH_SIZE_TRAIN, eval_batch_size=config.BATCH_SIZE_VAL,
        minority_class=config.MINORITY_CLASS, n_minority=config.N_MINORITY, n_val_per_class=config.N_VAL_PER_CLASS)

    train_costs, val_costs = train_model(
        model=model,
        num_epochs=config.EPOCHS,
        optimizer=optimizer,
        criterion=criterion,
        parameters=config,
        train_loader=train_loader,
        val_loader=val_loader
    )

    test_model = ResNet56()
    test_model.load_state_dict(torch.load('./ResNet56_model/final_gpu'))

    """Testing the model"""

    test_samples_num = len(test_loader.dataset)
    correct = 0

    test_model.eval().to(config.DEVICE, memory_format=memory_format(config))

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(config.DEVICE, memory_format=memory_format(config)), labels.to(config.DEVICE)

            with autocast(config):
                preds = test_model(inputs)
            _, predicted_output = torch.max(preds.data, 1)
            correct += (predicted_output == labels).float().sum().item()

    test_accuracy = correct/test_samples_num
    print(f"Test Accuracy: {test_accuracy}")