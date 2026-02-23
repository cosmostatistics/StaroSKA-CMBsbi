# StaroSKA-CMBsbi: Simulation-Based Inference for Inflation with SKA & CMB Data

A comprehensive Python package for simulation-based inference (SBI) in cosmology, combining 21 cm emission line observations from the Square Kilometre Array (SKA) with Planck CMB data to constrain inflation parameters.

## Overview

This project implements a machine learning-based approach to constrain inflationary cosmology using:
- **21 cm observations**: SKA lightcone simulations using `21cmFAST`
- **CMB data**: Planck temperature power spectra
- **Cosmological parameters**: CLASS-based power spectrum calculations
- **Neural networks**: Conditional Flow Matching (CFM) for inference

The package supports:
1. **Simulations** (`sim`): Generate mock 21 cm and CMB datasets
2. **Training** (`train`): Train inference and summary networks
3. **Evaluation** (`eval`): Compute posterior statistics and visualizations
4. **Combined workflow** (`treval`): Train and evaluate in one run

## Installation

### Requirements
- Python ≥ 3.11
- CUDA 11.8+ (for GPU acceleration, optional but recommended)
- GCC or Clang compiler (for C++ compilation)

### Setup

1. **Clone the repository**
```bash
git clone <repository-url>
cd StaroSKA-CMBsbi
```

2. **Install the package**
```bash
pip install -e .
```

This will:
- Install Python dependencies from `pyproject.toml`
- Compile the CLASS and 21cmFAST C/C++ libraries
- Set up the command-line interface

## Quick Start

### Run simulations
```bash
inf21 mode=sim
```

### Train models
```bash
inf21 mode=train
```

### Evaluate trained model
```bash
inf21 mode=eval evaluation.network=<network> evaluation.epoch=<epoch>
```

### Train and evaluate
```bash
inf21 mode=treval
```

## Configuration

The package uses Hydra for configuration management. Configuration files are located in `conf/`:

- **`conf/config.yaml`**: Main config with mode selection
- **`conf/data/`**: Data configuration (planck, SKA, etc.)
- **`conf/training/`**: Training hyperparameters
- **`conf/simulation/`**: Simulation settings
- **`conf/inference_net/`**: Inference network architecture (CFM)
- **`conf/summary_net/`**: Summary network architecture (CNN, ViT)
- **`conf/evaluation/`**: Evaluation metrics and settings

### Example commands with custom config
```bash
# Use SKA-only data
inf21 mode=sim data=ska_full

# Train with custom learning rate
inf21 mode=train training.lr=0.001

# Override with command line
inf21 mode=train +training.batch_size=64 training.epochs=100
```

## Project Structure

```
StaroSKA-CMBsbi/
├── README.md                 # This file
├── pyproject.toml           # Project metadata and dependencies
├── build_cffi.py            # CFFI build script for C libraries
├── conf/                    # Hydra configuration directory
│   └── config.yaml          # Main configuration
├── src/inflation21/         # Main package
│   ├── __main__.py          # CLI entry point
│   ├── simulate/            # Simulation module
│   │   ├── simulate.py      # Main simulation logic
│   │   └── calcfiles/       # Pre-computed data files
│   ├── train/               # Training module
│   │   └── train.py         # Training loop and utilities
│   ├── eval/                # Evaluation and plotting module
│   │   ├── evaluate.py      # Metrics computation
│   │   ├── plots.py         # Visualization
│   │   └── mutual_info.py   # Mutual information analysis
│   ├── model/               # Neural network architectures
│   │   ├── cfm.py           # Conditional Flow Matching
│   │   ├── cnn.py           # CNN summary network
│   │   ├── vit.py           # Vision Transformer summary network
│   │   └── mlp.py           # MLP baseline
│   ├── utils/               # Utility functions
│   │   ├── data_loader.py   # Data loading and preprocessing
│   │   ├── read_data.py     # Data I/O helpers
│   │   ├── augmentations.py # Data augmentation (rotations/reflections)
│   │   └── separator.py     # Logging utilities
│   ├── class/               # CLASS library (cosmology)
│   │   ├── cpp/             # C++ wrapper
│   │   └── Makefile         # CLASS build configuration
│   └── py21cmfast/          # 21cmFAST library (21cm simulations)
│       ├── src/             # C source code
│       └── cache_tools.py   # Cache management utilities
```

## Key Components

### Simulation Pipeline
The `simulate` module generates cosmological datasets:
1. **CLASS**: Computes matter power spectra for given cosmological parameters
2. **21cmFAST**: Simulates 21 cm brightness temperature fields
3. **Data Processing**: Converts to observational quantities (power spectra, multipole moments)
4. **Noise**: Adds realistic SKA and Planck noise models

### Model Architectures
- **Conditional Flow Matching (CFM)**: Generative model for posterior inference
- **Summary Networks**: CNN or Vision Transformer to compress observational data
- **Training**: Joint or separate optimization of inference and summary networks

### Evaluation
Compute posterior statistics:
- **Mean calibration**: How well predicted posteriors match true parameters
- **Rank statistics**: Distribution of parameter ranks
- **Coverage**: Fraction of true parameters in credible intervals
- **Mutual Information**: Information content of different data types
- **Corner plots**: Full posterior samples visualization

## Dependencies

Key dependencies include:
- `torch`: Deep learning framework
- `numpy`, `scipy`: Scientific computing
- `h5py`: HDF5 file handling
- `hydra-core`: Configuration management
- `CLASS`: Cosmological calculations (compiled from source)
- `21cmFAST`: 21 cm simulations (compiled from source)
- `tools21cm`: 21 cm analysis utilities
- `cosmotile`, `getdist`: Cosmology utilities
- `torchdiffeq`: ODE integration for flow matching

For the complete list, see `pyproject.toml`.


## Data Files

Pre-computed data files required for simulations and training:
- `inflate21/simulate/calcfiles/sim_bounds.npz`: Parameter bounds
- `inflate21/simulate/calcfiles/cls_stat.npz`: CMB multipole statistics
- `inflate21/simulate/calcfiles/ps_min_max.npz`: Power spectrum bounds
- `inflate21/simulate/calcfiles/plik_lite_files.npz`: Planck likelihood files
- `inflate21/simulate/calcfiles/opt_mocks/`: SKA noise models (optimistic)
- `inflate21/simulate/calcfiles/mod_mocks/`: SKA noise models (moderate)

These files should be placed in the appropriate directories before running simulations.

## Usage Examples

### Generate 100 simulations with different cosmologies
```bash
inf21 mode=sim simulation.n_samples=100
```

### Train inference network on Planck+SKA data
```bash
inf21 mode=train \
  data=ska-planck \
  training.network=inference \
  training.epochs=50
```

### Train summary network with CNN architecture
```bash
inf21 mode=train \
  data=ska_full \
  summary_net=cnn \
  training.batch_size=32
```

### Comprehensive evaluation after training
```bash
inf21 mode=eval \
  evaluation=everything \
  evaluation.network=<network_name> \
  evaluation.epoch=<epoch>
```

## References

The package builds on:
- **CLASS**: Lesgourgues, J. (2011), arXiv:1104.2932
- **21cmFAST**: Murray, S. G., et al. (2020), arXiv:2011.02200
- **Conditional Flow Matching**: Liphardt, M., et al. (2024)


**Last Updated**: 2026-02-23  
**Version**: 1.0.0