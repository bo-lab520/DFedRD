import argparse
import yaml
import torch
import numpy as np
import random
from src.data_utils import get_non_iid_partition, load_dataset
from src.topology import build_random_graph
from src.trainer import DFedRDTrainer
from src.utils import set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    set_seed(config['seed'])
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')

    # Load dataset
    train_dataset, test_dataset, num_classes = load_dataset(config['dataset'], config['data_dir'])

    # Non-IID partition
    client_data_indices = get_non_iid_partition(
        train_dataset, config['num_clients'], num_classes, config['dirichlet_alpha']
    )

    # Build graph
    neighbor_dict = build_random_graph(config['num_clients'], config['neighbors_per_client'])

    # Initialize trainer
    trainer = DFedRDTrainer(
        config=config,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        client_data_indices=client_data_indices,
        neighbor_dict=neighbor_dict,
        num_classes=num_classes,
        device=device
    )

    # Run training
    trainer.train()


if __name__ == "__main__":
    main()