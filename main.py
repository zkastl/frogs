import torch

from torch import optim
from torchsummary import summary
from model import *
from dataloader import *


class Config:
    def __init__(self, seed=1, blocks_per_stage=(9,9,9), stage_channels=(16,32,64)):
        self.SEED = seed
        self.BATCH_SIZE_TRAIN = 512
        self.BATCH_SIZE_VAL = 1024
        self.EPOCHS = 15
        self.LEARNING_RATE = 0.001
        self.DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.BBS = blocks_per_stage
        self.CHANNELS = stage_channels
        self.MODEL_STORE_PATH_BASE = './ResNet56_model'

if __name__ == "__main__":

    # settings
    IMAGE_SIZE = (3,32,32)

    # config1 - teacher
    config1 = Config(seed=1, blocks_per_stage=(9,9,9), stage_channels=(16,32,64))
    print(config1.DEVICE)
    model = ResNet56().to(config1.DEVICE)
    summary(model, IMAGE_SIZE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=config1.LEARNING_RATE)
    train_loader, val_loader, test_loader = Dataloader_cifar()

    train_costs, val_costs = train_model(
        model=model,
        num_epochs=config1.EPOCHS,
        optimizer=optimizer,
        criterion=criterion,
        parameters=config1,
        train_loader=train_loader,
        val_loader=val_loader,
        model_folder='./ResNet56_model'
    )

    # Testing the model
    test_model = ResNet56()
    test_model.load_state_dict(torch.load('./ResNet56_model/final_gpu'))
    test_samples_num = len(test_loader.dataset) # pyright: ignore[reportArgumentType]
    correct = 0

    test_model.eval().to(config1.DEVICE)

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(config1.DEVICE), labels.to(config1.DEVICE)

            preds = test_model(inputs)
            _, predicted_output = torch.max(preds.data, 1)
            correct += (predicted_output == labels).float().sum().item()

    test_accuracy = correct/test_samples_num
    print(f"Test Accuracy: {test_accuracy}")

    #####################################################

    # config2 - CE student
    config2 = Config(seed=1, blocks_per_stage=(1,1,1), stage_channels=(16,32,64))
    print(config2.DEVICE)
    model = ResNet8_Reference().to(config2.DEVICE)
    summary(model, IMAGE_SIZE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=config2.LEARNING_RATE)
    train_loader, val_loader, test_loader = Dataloader_cifar()

    train_costs, val_costs = train_model(
        model=model,
        num_epochs=config2.EPOCHS,
        optimizer=optimizer,
        criterion=criterion,
        parameters=config2,
        train_loader=train_loader,
        val_loader=val_loader,
        model_folder='./ResNet8_ref_model'
    )

    test_model = ResNet8_Reference()
    test_model.load_state_dict(torch.load('./ResNet8_ref_model/final_gpu'))

    # Testing the model
    test_samples_num = len(test_loader.dataset) # pyright: ignore[reportArgumentType]
    correct = 0

    test_model.eval().to(config2.DEVICE)
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(config2.DEVICE), labels.to(config2.DEVICE)

            preds = test_model(inputs)
            _, predicted_output = torch.max(preds.data, 1)
            correct += (predicted_output == labels).float().sum().item()

    test_accuracy = correct/test_samples_num
    print(f"Test Accuracy: {test_accuracy}")
