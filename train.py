
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from network import Mini9CNN


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"

BATCH_SIZE = 64
EPOCHS = 12
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

MODEL_PATH = "best_model.pth"

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(min(8, os.cpu_count() or 1))

print("Device:", DEVICE)


# --------------------------------------------------
# 2. Dataset
# --------------------------------------------------

class Mini9Dataset(Dataset):

    def __init__(self, root_dir, classes=None, augment=False):

        self.root_dir = Path(root_dir)
        self.augment = augment

        if classes is None:
            self.classes = sorted(
                folder.name
                for folder in self.root_dir.iterdir()
                if folder.is_dir()
            )
        else:
            self.classes = classes

        self.class_to_idx = {
            name: index
            for index, name in enumerate(self.classes)
        }

        self.samples = []

        extensions = {".jpg", ".jpeg", ".png", ".bmp"}

        for class_name in self.classes:

            class_dir = self.root_dir / class_name

            if not class_dir.is_dir():
                raise ValueError(
                    f"Missing class folder: {class_dir}"
                )

            for image_path in sorted(class_dir.iterdir()):

                if image_path.suffix.lower() in extensions:

                    self.samples.append(
                        (image_path, self.class_to_idx[class_name])
                    )

        print(
            f"{root_dir}: {len(self.samples)} images"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.augment:

            # Random horizontal flip
            if random.random() < 0.5:
                image = ImageOps.mirror(image)

            # Random crop with padding
            image = ImageOps.expand(
                image,
                border=4,
                fill=0
            )

            left = random.randint(0, 8)
            top = random.randint(0, 8)

            image = image.crop(
                (left, top, left + 32, top + 32)
            )

        # Convert image to tensor
        image_array = np.array(
            image,
            dtype=np.float32
        ) / 255.0

        image_tensor = torch.from_numpy(
            image_array
        ).permute(2, 0, 1)

        # Normalize RGB channels
        image_tensor = (image_tensor - 0.5) / 0.5

        return image_tensor, label


# --------------------------------------------------
# 3. Load training and validation data
# --------------------------------------------------

train_dataset = Mini9Dataset(
    TRAIN_DIR,
    augment=True
)

val_dataset = Mini9Dataset(
    VAL_DIR,
    classes=train_dataset.classes,
    augment=False
)

if len(train_dataset) == 0 or len(val_dataset) == 0:
    raise ValueError("Dataset is empty!")

if train_dataset.classes != val_dataset.classes:
    raise ValueError("Training and validation classes differ!")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nClasses:", train_dataset.classes)
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))


# --------------------------------------------------
# 4. Initialize CNN
# --------------------------------------------------

model = Mini9CNN(
    num_classes=len(train_dataset.classes)
).to(DEVICE)

criterion = nn.CrossEntropyLoss(
    label_smoothing=0.05
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0005
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS
)


# --------------------------------------------------
# 5. Training function
# --------------------------------------------------

def train_one_epoch():

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 100 == 0:
            print(
                f"Batch {batch_idx + 1}/{len(train_loader)}"
            )

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy


# --------------------------------------------------
# 6. Validation function
# --------------------------------------------------

@torch.no_grad()
def validate():

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in val_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    val_loss = running_loss / total
    val_accuracy = 100.0 * correct / total

    return val_loss, val_accuracy


# --------------------------------------------------
# 7. Main training loop
# --------------------------------------------------

best_accuracy = 0.0

print("\nStarting training...\n")

for epoch in range(EPOCHS):

    start_time = time.time()

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_accuracy = validate()

    scheduler.step()

    elapsed = time.time() - start_time

    print("\n" + "=" * 50)

    print(f"Epoch {epoch + 1}/{EPOCHS}")

    print(
        f"Training Loss: {train_loss:.4f} | "
        f"Training Accuracy: {train_accuracy:.2f}%"
    )

    print(
        f"Validation Loss: {val_loss:.4f} | "
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )

    print(f"Time: {elapsed / 60:.2f} minutes")

    print("=" * 50)

    # Save the best model
    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "classes": train_dataset.classes,
                "best_accuracy": best_accuracy,
            },
            MODEL_PATH
        )

        print("Best model saved!")

print("\nTraining completed!")

print(
    f"Best validation accuracy: {best_accuracy:.2f}%"
)

print("Saved model:", MODEL_PATH)