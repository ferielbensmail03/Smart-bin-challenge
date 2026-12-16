"""Train the model and keep its best version in model.pt.    Run: python train.py"""
import csv
import random
import sys
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from model import CLASSES, IMAGE_SIZE, build_model, eval_transform, head_of, load_model, save_model

# Your settings: change them, and write down what each change gives.
MODEL = "efficientnet_b0"           # mobilenet_v3_small | resnet18 | efficientnet_b0
EPOCHS = 25                         # more epochs: augmentation makes every epoch a little different
BATCH_SIZE = 32
LEARNING_RATE = 1e-3                # for the new head
BACKBONE_LR = 3e-4                  # 3x smaller for the old (pretrained) layers: we adjust them, we don't erase them
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1               # the model is never asked to be 100% sure: helps with ambiguous photos
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
NORMALIZE = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

# TO_DO 5: data augmentation. With 100 images per class, this matters.
# Every epoch, each training photo is changed at random, so the model sees "new" photos:
# another framing, another angle, another light. Test photos are taken in very different places, like these.
train_transform = T.Compose([
    T.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),          # zoom and framing
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),                                      # waste has no "up": a can upside down is still a can
    T.RandomRotation(20),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),   # light of the room, phone camera
    T.RandomGrayscale(p=0.1),                                   # forces the model to look at texture, not only colour
    T.ToTensor(),
    NORMALIZE,
    T.RandomErasing(p=0.25, scale=(0.02, 0.15)),                # hides a small piece: the label, a reflection...
])


def make_loaders(val_share=0.2, seed=2):
    """Keep 20% of each class for validation: images the model never trains on.
    That is only 100 images: a difference of 2 or 3 points between two trainings may be luck."""
    train_set = ImageFolder("data/train", transform=train_transform)
    val_set = ImageFolder("data/train", transform=eval_transform)
    assert train_set.classes == CLASSES, "data/train must contain exactly the 5 class folders"
    rng, train_ids, val_ids = random.Random(seed), [], []
    for c in range(len(CLASSES)):
        ids = [i for i, y in enumerate(train_set.targets) if y == c]
        rng.shuffle(ids)
        n = int(len(ids) * val_share)
        val_ids += ids[:n]
        train_ids += ids[n:]
    return (DataLoader(Subset(train_set, train_ids), BATCH_SIZE, shuffle=True),
            DataLoader(Subset(val_set, val_ids), BATCH_SIZE))


def train_one_epoch(model, loader, optimizer, loss_fn):
    """One pass over the training images. Return the average loss."""
    model.train()
    total = 0.0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 3: one training step.
        optimizer.zero_grad()                   # 1. forget the gradients of the previous batch
        outputs = model(images)                 # 2. forward: the model guesses
        loss = loss_fn(outputs, labels)         # 3. how wrong is it?
        loss.backward()                         # 4. backpropagation: which way to move each weight
        optimizer.step()                        # 5. move the weights a little

        total += loss.item() * len(images)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    """Return the accuracy on the loader, between 0 and 1."""
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 4: the predicted class is the one with the highest output.
        predictions = model(images).argmax(dim=1)
        correct += (predictions == labels).sum().item()

    return correct / len(loader.dataset)


@torch.no_grad()
def report_errors(val_loader, path="errors.csv"):
    """Look at the photos the best model gets wrong: accuracy per class, confusions, and a list in errors.csv."""
    model = load_model().to(DEVICE).eval()
    subset = val_loader.dataset
    files = [subset.dataset.samples[i][0] for i in subset.indices]
    truths, guesses = [], []
    for images, labels in val_loader:
        guesses += model(images.to(DEVICE)).argmax(dim=1).tolist()
        truths += labels.tolist()

    print("\nAccuracy per class:")
    for c, name in enumerate(CLASSES):
        mine = [g for t, g in zip(truths, guesses) if t == c]
        print(f"  {name:<10} {sum(g == c for g in mine) / max(len(mine), 1):.0%}")
    print("\nConfusion matrix (rows = truth, columns = prediction):")
    print("           " + " ".join(f"{n[:5]:>6}" for n in CLASSES))
    for c, name in enumerate(CLASSES):
        row = [sum(1 for t, g in zip(truths, guesses) if t == c and g == k) for k in range(len(CLASSES))]
        print(f"  {name:<9}" + " ".join(f"{v:>6}" for v in row))

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "truth", "prediction"])
        for file, t, g in zip(files, truths, guesses):
            if t != g:
                writer.writerow([file, CLASSES[t], CLASSES[g]])
    print(f"\nThe wrong photos are listed in {path}: open them, what do they have in common?")


def main(final=False):
    """final=True (python train.py final): once the settings are chosen, train on ALL 500 images
    (no validation, so we keep the model of the last epoch). 25% more images to learn from."""
    torch.manual_seed(0)
    train_loader, val_loader = make_loaders()
    if final:
        train_loader = DataLoader(ImageFolder("data/train", transform=train_transform), BATCH_SIZE, shuffle=True)
    model = build_model(MODEL).to(DEVICE)

    # Two learning rates: big for the new head, small for the pretrained layers we set free.
    head = list(head_of(model).parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    print(f"{MODEL} on {DEVICE}: {sum(p.numel() for p in head + backbone):,} parameters to train")
    optimizer = torch.optim.AdamW([{"params": head, "lr": LEARNING_RATE},
                                   {"params": backbone, "lr": BACKBONE_LR}], weight_decay=WEIGHT_DECAY)
    # The learning rate slowly goes down to 0 (cosine): big steps first, fine tuning at the end.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    best = -1.0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        scheduler.step()
        if final:
            save_model(model, MODEL)
            print(f"epoch {epoch}/{EPOCHS}  loss {loss:.3f}  (all 500 images, {time.time() - start:.0f} s)")
            continue
        accuracy = evaluate(model, val_loader)
        kept = ""
        if accuracy > best:
            best, kept = accuracy, "  <- saved"
            save_model(model, MODEL)
        print(f"epoch {epoch}/{EPOCHS}  loss {loss:.3f}  validation accuracy {accuracy:.1%}  ({time.time() - start:.0f} s){kept}")
    if final:
        print("Final model trained on all 500 images, saved in model.pt. Now: streamlit run app.py")
        return
    print(f"Best validation accuracy: {best:.1%}.")
    report_errors(val_loader)
    print("Now try it: streamlit run app.py")


if __name__ == "__main__":
    main(final="final" in sys.argv)
