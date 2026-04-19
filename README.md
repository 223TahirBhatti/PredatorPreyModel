# Predator-Prey Simulation

A professional Python simulation of the Lotka-Volterra predator-prey model using both SciPy's `solve_ivp` RK45 solver and a manual Euler method for numerical comparison.

## Features

- Object-oriented `PredatorPreyModel` implementation
- Coupled ODE solution with SciPy RK45
- Manual Euler solver for validation
- Time-series visualization of prey and predator populations
- Phase-plane plot with quiver arrows showing flow direction
- Console summary of major simulation findings

## Mathematical Model

The simulation solves the classical Lotka-Volterra equations:

```text
dx/dt = alpha * x - beta * x * y
dy/dt = delta * x * y - gamma * y
```

Where:

- `x` = prey population
- `y` = predator population
- `alpha` = prey growth rate
- `beta` = predation rate
- `delta` = predator reproduction efficiency
- `gamma` = predator death rate

## Default Parameters

- `alpha = 1.1`
- `beta = 0.4`
- `delta = 0.1`
- `gamma = 0.4`
- Initial populations: prey `10`, predator `5`

## Requirements

- Python 3.10+
- `numpy`
- `matplotlib`
- `scipy`

Install dependencies with:

```bash
python3 -m pip install -r requirements.txt
```

## Run

```bash
python3 predator_prey_simulation.py
```

In a desktop environment, the dashboard will open in a Matplotlib window. In a non-interactive environment, the dashboard is saved as `predator_prey_dashboard.png`.

## Output

The script produces:

- A time-series population plot
- A phase-plane plot with vector field arrows
- A console summary comparing Euler and RK45 solutions

## Project Files

- `predator_prey_simulation.py` - main simulation script
- `predator_prey_dashboard.png` - generated visualization output
- `requirements.txt` - Python dependencies

