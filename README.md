# Physics-Informed Neural Network (PINN) for Cooling Tower Modeling

A PyTorch implementation of Physics-Informed Neural Networks for modeling cooling tower performance. This project demonstrates how to incorporate physical laws into neural network training to improve model accuracy and generalization.

## Installation

1. Clone this repository:
```bash
git clone https://github.com/CodeKnight314/Cooling-Tower-PINN.git
cd Cooling-Tower-PINN
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Install Weights & Biases for experiment tracking:
```bash
wandb login
```

## Usage

### Training the Model

Run the training script with default configuration:

```bash
python train.py
```

To enable Weights & Biases logging for experiment tracking:

```bash
python train.py --wandb
```

The script will:
- Load the cooling tower dataset
- Initialize the PINN model
- Train using combined data loss and physics residual loss
- Save the best model checkpoint
- Optionally log metrics to Weights & Biases (when `--wandb` flag is used)

### Configuration

Modify `configs.yaml` to adjust training parameters:

```yaml
epochs: 500          # Number of training epochs
batch_size: 256      # Batch size for data loading
shuffle: True        # Shuffle data during training
step_size: 1000      # Learning rate scheduler step size
gamma: 0.25          # Learning rate decay factor

layers: [4, 12, 12, 12, 1]  # Neural network architecture
lr: 0.001           # Initial learning rate
```

### Dataset

The model uses the `cooling_tower_dataset.csv` file containing:
- **Water Inlet Temp (°C)**: Input water temperature
- **Air Temp (°C)**: Ambient air temperature
- **Water Flow Rate (L/s)**: Water flow rate through the tower
- **Air Velocity (m/s)**: Air velocity across the tower
- **Water Outlet Temp (°C)**: Target output temperature

**Dataset Source**: [Cooling Tower Optimization Dataset](https://www.kaggle.com/datasets/ziya07/cooling-tower-optimization-dataset) on Kaggle

## Physics Constraints

The PINN incorporates a simplified cooling tower physics model:

```
dT/dt = k * (T_air - T_water)
```

Where:
- `T_water` is the predicted water temperature
- `T_air` is the ambient air temperature
- `k = 0.1` is a heat transfer coefficient

The physics residual loss encourages the model to satisfy this differential equation.

## Project Structure

```
PINN/
├── train.py              # Main training script
├── model.py              # PINN model definition and physics constraints
├── dataset.py            # Data loading and preprocessing utilities
├── configs.yaml          # Training configuration
├── cooling_tower_dataset.csv  # Training dataset
├── requirements.txt      # Python dependencies
├── playground.ipynb      # Jupyter notebook for experimentation
├── checkpoints/          # Saved model checkpoints (created during training)
└── README.md            # This file
```

## Dependencies

- **PyTorch >= 2.0.0**: Deep learning framework
- **PyYAML >= 6.0**: Configuration file parsing
- **tqdm >= 4.64.0**: Progress bars
- **NumPy >= 1.21.0**: Numerical computations
- **pandas >= 1.5.0**: Data manipulation
- **wandb >= 0.13.0**: Experiment tracking

## Model Architecture

The PINN model is implemented as a fully-connected neural network with configurable architecture:

```python
class PINN(nn.Module):
    def __init__(self, layers: Tuple[int]):
        # Dynamically builds network from layer configuration
```

**Architecture Components:**
- **Input Layer**: 4 neurons corresponding to input features:
  - Water Inlet Temperature (°C)
  - Air Temperature (°C)
  - Water Flow Rate (L/s)
  - Air Velocity (m/s)
- **Hidden Layers**: Configurable fully-connected layers with Tanh activation
- **Output Layer**: 1 neuron predicting Water Outlet Temperature (°C)

**Default Configuration**: `[4, 12, 12, 12, 1]`
- 4 input features → 12 neurons → 12 neurons → 12 neurons → 1 output

### Network Construction

The network is built dynamically in the constructor:

```python
self.net = []
for i in range(len(layers) - 1):
    self.net.append(nn.Linear(layers[i], layers[i + 1]))
    if i != len(layers) - 2:  # No activation after output layer
        self.net.append(nn.Tanh())
self.net = nn.Sequential(*self.net)
```

This creates a sequence of Linear layers interleaved with Tanh activation functions.

### Physics-Informed Loss

The PINN incorporates physics constraints through the `physics_residual` function:

```python
def physics_residual(model: nn.Module, X: torch.Tensor, t_air: torch.Tensor):
    X.requires_grad_(True)  # Enable gradient computation

    t_pred = model(X)  # Forward pass
    dTdt = torch.autograd.grad(t_pred, X, torch.ones_like(t_pred), create_graph=True)[0]

    k = 0.1  # Heat transfer coefficient
    residual = dTdt - k * (t_air - t_pred)

    return residual
```

**Physics Constraint**: `dT/dt = k(T_air - T_water)`
- `dTdt`: Computed using automatic differentiation
- `k = 0.1`: Empirical heat transfer coefficient
- `residual`: Physics constraint violation measure

### Loss Function

The total loss combines data-driven and physics-informed components:

```
Total Loss = MSE(Data Loss) + λ × Physics Residual Loss
```

In accordance with practice norm, λ is set to 0.1 to balance performance
