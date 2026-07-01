# Maximally Robust Satisficing Bayesian Optimization

This repository implements a modular framework for MRSBO.


---

## Overview

The framework provides:

- Gaussian Process (GP) surrogate modeling (BoTorch / GPyTorch)
- Multiple acquisition functions (UCB, MES, StableOpt, MRSBO, AdveRS2)
- Robust and adversarial optimization variants
- Synthetic test functions (Branin, Hartmann, Gaussian Mixtures)
- Physics-based simulation (Robot Pushing)
- Configurable initialization strategies (Random, Sobol, LHS)
- Automatic logging and structured result storage

The system separates:

- Optimization problem definition  
- Surrogate model  
- Acquisition function  
- Simulation loop  
- Configuration and storage  


### Modular Components

- **Acquisition Functions**  
Acquisition functions are defined in `AF/acquisition_functions.py` using the BoTorch `MCAcquisitionFunction` class.

- **Test Functions / Environments**  
  New objective functions can be added by:
  1. Defining an evaluation function.
  2. Providing bounds.
  3. Defining parameter metadata.
  4. Registering the function in `run_BO.py`.

- **Initialization Strategies**  
  The sampler factory pattern allows straightforward integration of new sampling methods.

- **Simulation Logic**  
  The `Simulation` class operates independently of acquisition and surrogate design.



## Installation

Create a virtual environment and install dependencies:

```bash
pip install -r requirements.txt
```

## Settings

### Core

| Argument      | Description                                                                         | Default  |
|---------------|-------------------------------------------------------------------------------------|----------|
| `--seed`      | Random seed                                                                         | `1`      |
| `--surrogate` | Surrogate model type                                                                | `GP`     |
| `--af`        | Acquisition function (`MES`, `UCB`, `StableOpt`, `MaxMin_UCB`, `MRSBO`, `AdveRS2`) | `MRSBO`  |

---

### Problem Setup

| Argument             | Description                       | Default               |
|----------------------|-----------------------------------|-----------------------|
| `--function`         | Test function                     | `GaussianMixtureDense2D` |
| `--threshold`        | Robust satisficing threshold      |                       |
| `--n_iterations`     | Number of BO iterations           | `20`                  |
| `--n_initial_points` | Initial design size               | `5`                   |

---

### Optimization Mode

| Argument              | Description                                        | Default  |
|-----------------------|----------------------------------------------------|----------|
| `--maximize`          | Maximize objective                                 | `True`   |
| `--dynamic_threshold` | Adaptive threshold                                 | `False`  |
| `--continuous_AF_opt` | Use continuous optimizer for AF                    | `True`   |
| `--continuous_regret` | Use continuous optimizer for regret                | `True`   |
| `--visualize`         | Plot GP and AF at each iteration                   | `True`   |
| `--n_threads`         | Number of PyTorch threads                          | `10`     |
| `--initial_sampler`   | Initial design strategy (`random`, `sobol`, `lhs`) | `random` |

---

### Method-Specific Parameters

| Parameter               | Description                       | Default |
|-------------------------|-----------------------------------|---------|
| `--ucb_beta`            | UCB exploration parameter         | `2.0`   |
| `--stability_parameter` | Stability parameter for StableOpt | `0.17`  |
| `--advers2_epsilon_t`   | Perturbation size for AdveRS2     | `0.25`  |

### MRSBO-Specific Parameters

| Parameter                        | Description                           | Default    |
|----------------------------------|---------------------------------------|------------|
| `--mrsbo_level_set_base_samples` | Base samples for level-set estimation | `100`      |
| `--mrsbo_max_value_samples`      | Samples for max-value estimation      | `100`      |
| `--mrsbo_n_basis`                | Number of basis functions             | `100`      |
| `--mrsbo_split_samples`          | Sample splitting parameter            | `1`        |
| `--mrsbo_mode`                   | MRSBO mode                            | `noisy_IG` |

## Output

Results are saved under the base path defined in `config.yaml`.

## Running the code

Example:

```bash
python -m src.BO.run_BO \
    --function GaussianMixtureDense2D \
    --af MRSBO \
    --n_iterations 30 \
    --seed 42
```
