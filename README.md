# DFedRD: Personalized Learning via Representation Distillation in Decentralized Federated Learning

This repository contains the official implementation of the paper:  
**"Personalized Learning via Representation Distillation in Decentralized Federated Learning"**  
by Dong Zhao, Bing Liu, Yuanlun Xie, Jinshan Lai, and Nan Zhou.


## Overview

DFedRD is a novel decentralized federated learning framework that replaces heavy model parameter transmission with lightweight **data representation exchange**. Each client shares per-class mean representations with its neighbors and aligns its own representations with the aggregated neighbor representations as a regularization term. This approach significantly reduces communication cost while improving personalized model accuracy, especially under non-IID data distributions.

## Requirements

- Python >= 3.8
- PyTorch >= 1.10
- torchvision >= 0.11
- numpy, pyyaml, tqdm, matplotlib

Install dependencies:
```bash 
pip install -r requirements.txt
```

Run
```bash 
python main.py --config config.yaml
```