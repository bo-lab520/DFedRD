import torch
import random
import numpy as np

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def evaluate_accuracy(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs, _ = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total

def average_dicts(dict_list):
    """Average list of dictionaries with tensor values."""
    if not dict_list:
        return {}
    result = {}
    keys = set().union(*[d.keys() for d in dict_list])
    for key in keys:
        values = [d[key] for d in dict_list if key in d]
        if values:
            result[key] = torch.stack(values).mean(dim=0)
    return result