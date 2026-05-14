import torch
import os
import json
from tqdm import tqdm
from collections import defaultdict
from src.models import get_model
from src.client import DFedRDClient
from src.data_utils import get_dataloader
from src.utils import average_dicts, evaluate_accuracy


class DFedRDTrainer:
    def __init__(self, config, train_dataset, test_dataset, client_data_indices, neighbor_dict, num_classes, device):
        self.config = config
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.client_indices = client_data_indices
        self.neighbors = neighbor_dict
        self.num_clients = config['num_clients']
        self.num_classes = num_classes
        self.device = device
        self.rounds = config['rounds']
        self.alpha = config['alpha']
        self.results_dir = config['results_dir']
        os.makedirs(self.results_dir, exist_ok=True)

        # Initialize clients
        self.clients = {}
        for cid in range(self.num_clients):
            model = get_model(config['dataset'], num_classes, device)
            loader = get_dataloader(train_dataset, client_data_indices[cid], config['batch_size'], shuffle=True)
            self.clients[cid] = DFedRDClient(
                client_id=cid, model=model, train_loader=loader, device=device,
                alpha=self.alpha, learning_rate=config['learning_rate'],
                momentum=config['momentum'], weight_decay=config['weight_decay'],
                local_epochs=config['local_epochs']
            )

        # Test loader for global evaluation (we average client accuracies)
        self.test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False)

    def communicate_representations(self, round_num):
        """Exchange per-class mean representations between neighbors."""
        # First, each client computes its representations (after local training)
        rep_send = {}
        for cid, client in self.clients.items():
            # Representations are computed after local training in `local_train`
            # We will store them in a separate step. For simplicity, we compute before communication.
            if round_num == 0:
                # First round: no previous training, compute initial representations
                rep_send[cid] = client.compute_class_representations()
            else:
                # After training, client.new_reps is returned from local_train
                pass
        # For subsequent rounds, we get reps from local_train return value
        # So we manage this in the training loop.
        pass

    def train(self):
        # Initialize representation targets (first round: no regularization)
        for cid, client in self.clients.items():
            client.set_rep_targets(None)

        history = {'acc': [], 'loss': []}

        for round_idx in range(self.rounds):
            print(f"\n=== Round {round_idx + 1}/{self.rounds} ===")

            # Step 1: Local training and compute new representations
            new_reps_all = {}
            for cid, client in tqdm(self.clients.items(), desc="Local Training"):
                new_reps = client.local_train(round_idx)
                new_reps_all[cid] = new_reps

            # Step 2: Communication - each client sends its representations to neighbors
            # Build aggregated targets for each client
            aggregated_targets = {cid: defaultdict(list) for cid in self.clients}
            for cid in self.clients:
                for neigh in self.neighbors[cid]:
                    if neigh in new_reps_all:
                        for class_id, rep in new_reps_all[neigh].items():
                            aggregated_targets[cid][class_id].append(rep)

            # Step 3: Compute average per class for each client
            for cid in self.clients:
                targets = {}
                for class_id, rep_list in aggregated_targets[cid].items():
                    if rep_list:
                        targets[class_id] = torch.stack(rep_list).mean(dim=0)
                self.clients[cid].set_rep_targets(targets)

            # Step 4: Evaluate accuracy after this round
            acc = self.evaluate_global_accuracy()
            history['acc'].append(acc)
            print(f"Round {round_idx + 1} Average Accuracy: {acc:.2f}%")

            # Save intermediate results
            if (round_idx + 1) % 20 == 0:
                self.save_results(history)

        self.save_results(history)
        print("Training completed.")

    def evaluate_global_accuracy(self):
        """Compute average test accuracy across all clients."""
        total_acc = 0.0
        for cid, client in self.clients.items():
            acc = evaluate_accuracy(client.model, self.test_loader, self.device)
            total_acc += acc
        return total_acc / self.num_clients

    def save_results(self, history):
        path = os.path.join(self.results_dir, f"results_N{self.config['neighbors_per_client']}.json")
        with open(path, 'w') as f:
            json.dump(history, f)