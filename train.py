import torch
import torch.nn as nn
import yaml
import os
import argparse
from tqdm import tqdm
import numpy as np
from model import PINN, physics_residual
from dataset import load_dataset

def load_config(config_path: str = "configs.yaml"):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train PINN model")
    parser.add_argument('--wandb', action='store_true', default=False,
                       help='Enable Weights & Biases logging (default: False)')
    return parser.parse_args()

def setSeed(seed: int = 1879): 
    torch.manual_seed(seed)
    np.random.seed(seed)

def pinnTrain(config: dict, use_wandb: bool = False):
    setSeed()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if use_wandb:
        import wandb

    model = PINN(config['layers']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config['step_size'], gamma=config['gamma'])
    criterion = nn.MSELoss()

    train_loader, test_loader = load_dataset(
        path="cooling_tower_dataset.csv",
        batch_size=config['batch_size'],
        shuffle=config['shuffle']
    )

    if use_wandb:
        wandb.init(project="pinn", config=config)

    for epoch in tqdm(range(config['epochs']), desc="Epochs"):

        training_loss = 0
        for batch_x, batch_y in tqdm(train_loader, desc="Training", leave=False):
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y) + 0.1 * physics_residual(model, batch_x, batch_y).mean()
            training_loss += loss.item()
            loss.backward()
            optimizer.step()


        training_loss /= len(train_loader)

        best_loss = float('inf')
        with torch.no_grad():
            test_loss = 0
            for batch_x, batch_y in tqdm(test_loader, desc="Testing", leave=False):
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                test_loss += criterion(model(batch_x), batch_y).item()

            test_loss /= len(test_loader)

            if test_loss < best_loss:
                best_loss = test_loss
                os.makedirs("checkpoints", exist_ok=True)
                torch.save(model.state_dict(), os.path.join("checkpoints", "best_model.pth"))

        if use_wandb:
            wandb.log({
                "epoch": epoch,
                "training_loss": training_loss,
                "test_loss": test_loss
            })

        scheduler.step() 

if __name__ == "__main__":
    args = parse_args()
    config = load_config()
    pinnTrain(config, args.wandb)