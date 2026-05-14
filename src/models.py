import torch
import torch.nn as nn
import torch.nn.functional as F


class MNIST_CNN(nn.Module):
    """Custom CNN for MNIST (two conv layers + two fully connected)"""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.pool = nn.MaxPool2d(2)
        self.dropout1 = nn.Dropout2d(0.25)
        self.fc1 = nn.Linear(64 * 12 * 12,
                             128)  # after two pools: 28->14->12? Actually: 28->26->13->11? Let's compute properly
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x)  # [1,28,28] -> [32,26,26]
        x = F.relu(x)
        x = self.conv2(x)  # -> [64,24,24]
        x = F.relu(x)
        x = self.pool(x)  # -> [64,12,12]
        x = self.dropout1(x)
        x = torch.flatten(x, 1)  # -> [64*12*12]
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        representation = x  # representation before final classifier
        x = self.fc2(x)
        return x, representation


class ResNet18_CIFAR(nn.Module):
    """ResNet18 for CIFAR (32x32 input) - output representation from penultimate layer"""

    def __init__(self, num_classes=10):
        super().__init__()
        from torchvision.models import resnet18
        self.backbone = resnet18(num_classes=num_classes)
        # modify first conv for 32x32 (kernel 3, stride 1, padding 1)
        self.backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.backbone.maxpool = nn.Identity()  # no initial maxpool for 32x32
        # get feature dimension before final FC
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 32, 32)
            feat = self.backbone(dummy)
            self.feat_dim = feat.shape[1]
        # replace final FC to return both logits and representation
        self.fc = nn.Linear(self.feat_dim, num_classes)

    def forward(self, x):
        # forward up to penultimate layer
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x)
        representation = torch.flatten(x, 1)  # [batch, feat_dim]
        logits = self.fc(representation)
        return logits, representation


def get_model(dataset, num_classes, device):
    if dataset == 'mnist':
        model = MNIST_CNN(num_classes)
    elif dataset in ['cifar10', 'cifar100']:
        model = ResNet18_CIFAR(num_classes)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return model.to(device)