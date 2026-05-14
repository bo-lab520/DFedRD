import torch
import torch.nn as nn
import torch.optim as optim
from collections import defaultdict


class DFedRDClient:
    def __init__(self, client_id, model, train_loader, device, alpha, learning_rate, momentum, weight_decay,
                 local_epochs):
        self.id = client_id
        self.model = model
        self.train_loader = train_loader
        self.device = device
        self.alpha = alpha
        self.local_epochs = local_epochs
        self.optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum, weight_decay=weight_decay)
        self.criterion = nn.CrossEntropyLoss()

        # Representation targets from neighbors (per class)
        self.rep_targets = None  # dict: class_id -> tensor (representation)

    def set_rep_targets(self, rep_targets):
        """Set the aggregated neighbor representations for regularization."""
        self.rep_targets = rep_targets

    def compute_class_representations(self):
        """Compute per-class mean representation using current model."""
        self.model.eval()
        class_reps = defaultdict(list)
        with torch.no_grad():
            for inputs, labels in self.train_loader:
                inputs = inputs.to(self.device)
                _, reps = self.model(inputs)  # reps shape [batch, rep_dim]
                for rep, label in zip(reps, labels):
                    class_reps[label.item()].append(rep.cpu())
        # average
        class_rep_mean = {}
        for c, rep_list in class_reps.items():
            class_rep_mean[c] = torch.stack(rep_list).mean(dim=0)
        return class_rep_mean

    def train_one_epoch(self):
        self.model.train()
        total_loss = 0.0
        for inputs, labels in self.train_loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            logits, representations = self.model(inputs)
            # Cross entropy loss
            ce_loss = self.criterion(logits, labels)
            # Representation alignment loss (if targets exist)
            reg_loss = torch.tensor(0.0, device=self.device)
            if self.rep_targets is not None:
                batch_reg = 0.0
                for i, label in enumerate(labels):
                    label_item = label.item()
                    if label_item in self.rep_targets:
                        target = self.rep_targets[label_item].to(self.device)
                        batch_reg += torch.norm(representations[i] - target, p=2)
                if len(labels) > 0:
                    reg_loss = batch_reg / len(labels)
            loss = ce_loss + self.alpha * reg_loss
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    def local_train(self, round_num):
        """Perform local training for `local_epochs` epochs."""
        for _ in range(self.local_epochs):
            loss = self.train_one_epoch()
        # After training, compute new representations to share in next round
        new_reps = self.compute_class_representations()
        return new_reps