import random
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.nn as nn
import statistics

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cpu")

data_path = "data"
train_dir = f'{data_path}/train'
eval_dir = f'{data_path}/test'

evaluation_transform = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

train_transform_augmented = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.RandomRotation(
        50,
        interpolation=transforms.InterpolationMode.NEAREST,
    ),
    transforms.RandomResizedCrop(
        200,
        scale=(0.9, 1.0),
        ratio=(0.9, 1.1),
        interpolation=transforms.InterpolationMode.BILINEAR,
    ),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

train_dataset = datasets.ImageFolder(train_dir, transform=evaluation_transform)
train_dataset_augmented = datasets.ImageFolder(train_dir, transform=train_transform_augmented)
evaluation_dataset = datasets.ImageFolder(eval_dir, transform=evaluation_transform)

loader_generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(
    train_dataset,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=loader_generator,
)
gen_augmented = torch.Generator().manual_seed(SEED)
train_loader_augmented = DataLoader(
    train_dataset_augmented,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=gen_augmented,
)
evaluation_loader = DataLoader(
    evaluation_dataset,
    batch_size=20,
    shuffle=False,
    num_workers=0,
)

class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = nn.functional.relu(self.hidden(x))
        return self.output(x)

def create_loading(loader, is_training):
    running_loss = 0.0
    running_correct = 0
    total_examples = 0

    for images, labels in loader:
        images = images.to(device)
        targets = labels.float().unsqueeze(1).to(device)

        if is_training:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                outputs = model(images)
                loss = criterion(outputs, targets)

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        preds = (torch.sigmoid(outputs) >= 0.5).float()
        running_correct += (preds == targets).sum().item()
        total_examples += batch_size

    return running_loss / total_examples, running_correct / total_examples


model = HairModel().to(device)
print(sum(p.numel() for p in model.parameters()))

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.002,
    momentum=0.8,
)

history = {
    "train_loss": [],
    "train_accuracy": [],
    "evaluation_loss": [],
    "evaluation_accuracy": [],
}

num_epochs = 10

#for epoch in range(num_epochs):
#    model.train()
#    train_loss, train_accuracy = create_loading( train_loader, is_training=True )
#    model.eval()
#
#    eval_loss, eval_accuracy = create_loading(evaluation_loader, is_training=False)
#
#    history["train_loss"].append(train_loss)
#    history["train_accuracy"].append(train_accuracy)
#    history["evaluation_loss"].append(eval_loss)
#    history["evaluation_accuracy"].append(eval_accuracy)
#
#
#
#with open("history_baseline.json", "w", encoding="utf-8") as f:
#    json.dump(history, f, indent=4)
#

history_augmented = {
    "train_loss": [],
    "train_accuracy": [],
    "evaluation_loss": [],
    "evaluation_accuracy": [],
}

#for epoch in range(10):
#    model.train()
#    train_loss, train_accuracy = create_loading(train_loader_augmented, is_training=True)
#
#    model.eval()
#    eval_loss, eval_accuracy = create_loading(evaluation_loader, is_training=False)
#
#    history_augmented["train_loss"].append(train_loss)
#    history_augmented["train_accuracy"].append(train_accuracy)
#    history_augmented["evaluation_loss"].append(eval_loss)
#    history_augmented["evaluation_accuracy"].append(eval_accuracy)

#with open("history_augmented.json", "w", encoding="utf-8") as f:
#    json.dump(history_augmented, f, indent=4)

with open("history_augmented.json", "r", encoding="utf-8") as f:
    history_aug = json.load(f)

with open("history_baseline.json", "r", encoding="utf-8") as f:
    history = json.load(f)


median_train_acc = np.median(history["train_accuracy"])
std_train_loss = np.std(history["train_loss"], ddof=0)

median_evaluation_loss = np.median(history["evaluation_loss"])
mean_aug_eval_loss = np.mean(history_aug["evaluation_loss"])

last_five_eval_acc = history_aug["evaluation_accuracy"][-5:]
mean_last_five = np.mean(last_five_eval_acc)

print(f"Median train_acc: {median_train_acc:.2f} (full: {median_train_acc})")
print(f"Std train_loss (ddof=0): {std_train_loss:.3f} (exact: {std_train_loss})")
print(f"Mean aug eval_loss: {mean_aug_eval_loss:.3f} (exact: {mean_aug_eval_loss})")
print(f"Mean (rounded to 2 decimals): {mean_last_five:.2f} (exact: {mean_last_five})")


