import torch

from torch import optim
from torchsummary import summary
from model import *
from dataloader import *


class Config:
    def __init__(self):
        self.SEED = 1
        self.BATCH_SIZE_TRAIN = 512
        self.BATCH_SIZE_VAL = 1024
        self.EPOCHS = 15
        self.LEARNING_RATE = 0.001
        self.DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

if __name__ == "__main__":
    config = Config()
    print(config.DEVICE)
    model = ResNet56().to(config.DEVICE)
    summary(model, (3,32,32))
    criterion = nn.CrossEntropyLoss()
    #optimizer = optim.SGD(model.parameters(), lr=config.LEARNING_RATE)
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    train_loader, val_loader, test_loader = Dataloader_cifar()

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

    # Testing the model
    test_samples_num = len(test_loader.dataset) # pyright: ignore[reportArgumentType]
    correct = 0

    test_model.eval().to(config.DEVICE)

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(config.DEVICE), labels.to(config.DEVICE)

            preds = test_model(inputs)
            _, predicted_output = torch.max(preds.data, 1)
            correct += (predicted_output == labels).float().sum().item()

    test_accuracy = correct/test_samples_num
    print(f"Test Accuracy: {test_accuracy}")