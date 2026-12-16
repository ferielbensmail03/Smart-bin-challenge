"""The model: which network, how images enter it, how it is saved."""
import torch
import torchvision
from torch import nn
from torchvision import transforms as T

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]       # keep this order
MODELS = ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]      # the only three allowed
IMAGE_SIZE = 224

# Our ideas (explained in the About tab of the app):
DROPOUT = 0.3          # a dropout layer in the new head: fights overfitting with only 400 training images
FREE_BLOCKS = 4        # the last 4 blocks of the backbone are trained too (fine-tuning), the rest stays frozen

# What every image goes through before entering the network (validation, test, app).
eval_transform = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def last_blocks(model, name):
    """The last FREE_BLOCKS blocks of the backbone: the ones that see shapes and textures, not just edges."""
    if name == "resnet18":
        return [model.layer3, model.layer4][-FREE_BLOCKS:] if FREE_BLOCKS else []
    return list(model.features[-FREE_BLOCKS:]) if FREE_BLOCKS else []


def head_of(model):
    """The new layers we added (they get a bigger learning rate in train.py)."""
    return model.fc if isinstance(model, torchvision.models.ResNet) else model.classifier[-1]


def build_model(name, pretrained=True):
    """Return the network `name` with 5 outputs, one per class."""
    if name not in MODELS:
        raise ValueError(f"Choose one of {MODELS}")
    model = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)

    # TO_DO 1: adapt the network to our 5 classes.
    # b) Freeze everything first...
    for p in model.parameters():
        p.requires_grad = False
    # ...then free the last blocks of the backbone (fine-tuning).
    for block in last_blocks(model, name):
        for p in block.parameters():
            p.requires_grad = True

    # a) Replace the last layer by a new head: Dropout + Linear with 5 outputs (new layers are trainable by default).
    if name == "resnet18":
        model.fc = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(model.fc.in_features, len(CLASSES)))
    else:
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(in_features, len(CLASSES)))

    return model


@torch.no_grad()
def predict(model, images):
    """images: list of PIL images. Return a tensor (number of images, 5) of probabilities."""
    model.eval()

    # TO_DO 2: images -> probabilities.
    # a) Apply eval_transform to each image and stack the results into one batch.
    device = next(model.parameters()).device
    batch = torch.stack([eval_transform(image) for image in images]).to(device)
    # b) Softmax turns the outputs into probabilities that sum to 1.
    #    Creative idea (test-time augmentation): we also look at the mirrored image and average both answers.
    #    A bottle is still a bottle when mirrored, and averaging two views makes the answer more stable.
    probabilities = torch.softmax(model(batch), dim=1)
    mirrored = torch.softmax(model(torch.flip(batch, dims=[3])), dim=1)
    return ((probabilities + mirrored) / 2).cpu()


def save_model(model, name, path="model.pt"):
    torch.save({"name": name, "weights": model.state_dict()}, path)


def load_model(path="model.pt"):
    saved = torch.load(path, map_location="cpu")
    model = build_model(saved["name"], pretrained=False)
    model.load_state_dict(saved["weights"])
    return model.eval()


