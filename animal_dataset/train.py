# train.py
# Trains a ResNet18 model on all 37 cat and dog breeds from the Oxford-IIIT Pet dataset
# and saves the best model to ./model/pet_breed_model.pth along with ./model/class_names.json.

import json
import os
import re

import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

# -----------------------------
# SETTINGS & PATHS
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "animal_dataset_raw", "images")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "pet_breed_model.pth")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")

IMAGE_EXTS = (".jpg", ".jpeg", ".png")
BATCH_SIZE = 32
EPOCHS = 6
LEARNING_RATE = 0.0003
RANDOM_STATE = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# STEP 1: READ ALL IMAGES & BREED NAMES
# Filenames look like "Abyssinian_1.jpg" or "basset_hound_12.jpg"
# -----------------------------
def load_image_list(images_dir):
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f"Dataset images folder not found: {images_dir}")

    paths = []
    breed_names = []
    for fname in sorted(os.listdir(images_dir)):
        if not fname.lower().endswith(IMAGE_EXTS):
            continue
        match = re.match(r"^(.+)_\d+\.(jpg|jpeg|png)$", fname, re.IGNORECASE)
        if not match:
            continue
        paths.append(os.path.join(images_dir, fname))
        breed_names.append(match.group(1))

    classes = sorted(set(breed_names))
    class_to_idx = {name: i for i, name in enumerate(classes)}
    labels = [class_to_idx[name] for name in breed_names]
    return paths, labels, classes


# -----------------------------
# STEP 2: SIMPLE DATASET CLASS
# -----------------------------
class PetDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


# -----------------------------
# STEP 3: EVALUATE ON UNSEEN TEST IMAGES
# -----------------------------
def evaluate(model, loader):
    model.eval()
    correct_top1 = 0
    correct_top3 = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)

            # Top-1 accuracy (is the #1 guess right?)
            preds = outputs.argmax(dim=1)
            correct_top1 += (preds == labels).sum().item()

            # Top-3 accuracy (is the right breed in the top 3 guesses?)
            top3 = outputs.topk(3, dim=1).indices
            correct_top3 += (top3 == labels.unsqueeze(1)).any(dim=1).sum().item()

            total += labels.size(0)

    return correct_top1 / total, correct_top3 / total


def main():
    print("Using device:", DEVICE)

    paths, labels, classes = load_image_list(IMAGES_DIR)
    num_classes = len(classes)
    print(f"Found {len(paths)} images across {num_classes} breeds.")

    # Save class names so the web app knows which number matches which breed
    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)

    # Split 80% for training, 20% for testing (balanced across every breed)
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        paths, labels, test_size=0.2, random_state=RANDOM_STATE, stratify=labels
    )
    print(f"Training images: {len(train_paths)} | Testing images: {len(test_paths)}")

    # Image preparation (normalization matches the pretrained ResNet18 model)
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(
        PetDataset(train_paths, train_labels, train_transform),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    test_loader = DataLoader(
        PetDataset(test_paths, test_labels, test_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # Load pretrained ResNet18 and change its final layer to predict our 37 breeds
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(DEVICE)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_acc = 0.0
    print("\nStarting training...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, batch_labels in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            images = images.to(DEVICE)
            batch_labels = batch_labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, batch_labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == batch_labels).sum().item()
            total += batch_labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total
        test_acc, test_top3 = evaluate(model, test_loader)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Loss: {train_loss:.3f} | "
            f"Train Acc: {train_acc:.1%} | "
            f"Test Acc: {test_acc:.1%} | "
            f"Top-3 Acc: {test_top3:.1%}"
        )

        # Save the best model based on unseen test accuracy
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  -> Saved new best model ({best_acc:.1%})")

    print(f"\nTraining complete! Best test accuracy: {best_acc:.1%}")
    print(f"Model saved at: {MODEL_PATH}")
    print(f"Class names saved at: {CLASS_NAMES_PATH}")


if __name__ == "__main__":
    main()
