"""Professional Lotka-Volterra predator-prey simulation.

This module models two interacting species with the classical
Lotka-Volterra system of coupled ordinary differential equations (ODEs):

    dx/dt = alpha * x - beta * x * y
    dy/dt = delta * x * y - gamma * y

where:
    x(t) is the prey population
    y(t) is the predator population
    alpha controls prey growth in the absence of predators
    beta controls prey loss from predator-prey encounters
    delta controls predator growth due to successful predation
    gamma controls predator decline in the absence of prey

Two numerical approaches are provided:
1. SciPy's adaptive RK45 method through scipy.integrate.solve_ivp
2. A manual forward Euler method for validation and comparison

Running this file generates a high-quality Matplotlib dashboard and prints
an analytical summary of the simulation to the console.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Dict, Tuple

default_mpl_dir = Path.home() / ".matplotlib"
if not os.access(default_mpl_dir.parent, os.W_OK) or (
    default_mpl_dir.exists() and not os.access(default_mpl_dir, os.W_OK)
):
    os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="matplotlib-"))

import matplotlib.pyplot as plt
import numpy as np

try:
    from scipy.integrate import solve_ivp
except ImportError as exc:  # pragma: no cover - dependency guard
    raise SystemExit(
        "SciPy is required to run this simulation. Install it with "
        "`python3 -m pip install scipy` and rerun the script."
    ) from exc


@dataclass
class PredatorPreyModel:
    """Lotka-Volterra predator-prey model with numerical solvers.

    Attributes:
        alpha: Intrinsic prey growth rate.
        beta: Predation rate coefficient.
        delta: Predator reproduction rate per prey consumed.
        gamma: Predator mortality rate.
    """

    alpha: float
    beta: float
    delta: float
    gamma: float

    def derivatives(self, time: float, state: np.ndarray) -> np.ndarray:
        """Return the instantaneous population derivatives.

        The time argument is unused mathematically because the system is
        autonomous, but it is included to match standard ODE solver APIs.

        Args:
            time: Simulation time.
            state: Two-element array-like containing [prey, predator].

        Returns:
            NumPy array containing [dx/dt, dy/dt].
        """

        prey, predator = state
        dprey_dt = self.alpha * prey - self.beta * prey * predator
        dpredator_dt = self.delta * prey * predator - self.gamma * predator
        return np.array([dprey_dt, dpredator_dt], dtype=float)

    def solve_with_rk45(
        self,
        t_span: Tuple[float, float],
        initial_state: Tuple[float, float],
        num_points: int = 1000,
    ) -> Dict[str, np.ndarray]:
        """Solve the ODE system with SciPy's adaptive RK45 integrator.

        Args:
            t_span: Start and end times for the simulation interval.
            initial_state: Initial prey and predator populations.
            num_points: Number of evenly spaced output samples.

        Returns:
            Dictionary containing the sampled time vector and populations.
        """

        t_eval = np.linspace(t_span[0], t_span[1], num_points)
        solution = solve_ivp(
            fun=self.derivatives,
            t_span=t_span,
            y0=np.asarray(initial_state, dtype=float),
            method="RK45",
            t_eval=t_eval,
            dense_output=False,
            rtol=1e-8,
            atol=1e-10,
        )

        if not solution.success:
            raise RuntimeError(f"RK45 solver failed: {solution.message}")

        return {
            "t": solution.t,
            "prey": solution.y[0],
            "predator": solution.y[1],
        }


class EulerSolver:
    """Forward Euler solver for validating the adaptive RK45 solution.

    The Euler method advances the solution by:

        X_(n+1) = X_n + h * f(t_n, X_n)

    where h is the time step and f is the Lotka-Volterra derivative vector.
    This method is simple and interpretable, but it is first-order accurate
    and typically less stable than RK45 for a given step size.
    """

    def __init__(self, model: PredatorPreyModel) -> None:
        """Store a reference to the predator-prey model."""

        self.model = model

    def solve(
        self,
        t_span: Tuple[float, float],
        initial_state: Tuple[float, float],
        step_size: float = 0.01,
    ) -> Dict[str, np.ndarray]:
        """Integrate the system with the forward Euler method.

        Args:
            t_span: Start and end times for the simulation interval.
            initial_state: Initial prey and predator populations.
            step_size: Fixed numerical time step.

        Returns:
            Dictionary containing the time vector and populations.
        """

        start, end = t_span
        num_steps = int(np.floor((end - start) / step_size)) + 1
        time_values = np.linspace(start, start + step_size * (num_steps - 1), num_steps)
        states = np.zeros((num_steps, 2), dtype=float)
        states[0] = np.asarray(initial_state, dtype=float)

        for index in range(1, num_steps):
            current_state = states[index - 1]
            derivatives = self.model.derivatives(time_values[index - 1], current_state)
            next_state = current_state + step_size * derivatives

            # Population counts should remain physically meaningful.
            states[index] = np.maximum(next_state, 0.0)

        return {
            "t": time_values,
            "prey": states[:, 0],
            "predator": states[:, 1],
        }


def compute_summary_metrics(
    rk45_results: Dict[str, np.ndarray],
    euler_results: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Compute headline metrics for console reporting.

    Euler and RK45 are sampled on the same number of points so that their
    trajectories can be compared directly.
    """

    prey_error = np.abs(rk45_results["prey"] - euler_results["prey"])
    predator_error = np.abs(rk45_results["predator"] - euler_results["predator"])

    prey_peak_index = int(np.argmax(rk45_results["prey"]))
    predator_peak_index = int(np.argmax(rk45_results["predator"]))

    return {
        "prey_peak": float(rk45_results["prey"][prey_peak_index]),
        "prey_peak_time": float(rk45_results["t"][prey_peak_index]),
        "predator_peak": float(rk45_results["predator"][predator_peak_index]),
        "predator_peak_time": float(rk45_results["t"][predator_peak_index]),
        "final_prey_rk45": float(rk45_results["prey"][-1]),
        "final_predator_rk45": float(rk45_results["predator"][-1]),
        "prey_mae": float(np.mean(prey_error)),
        "predator_mae": float(np.mean(predator_error)),
        "prey_max_error": float(np.max(prey_error)),
        "predator_max_error": float(np.max(predator_error)),
    }


def create_dashboard(
    model: PredatorPreyModel,
    rk45_results: Dict[str, np.ndarray],
    euler_results: Dict[str, np.ndarray],
    output_path: str = "predator_prey_dashboard.png",
) -> None:
    """Render a professional two-panel dashboard.

    The left panel shows both numerical solutions over time.
    The right panel shows the phase plane and a quiver field representing
    the local direction of system flow.
    """

    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)

    time_axis = axes[0]
    time_axis.plot(
        rk45_results["t"],
        rk45_results["prey"],
        label="Prey (RK45)",
        color="#1f77b4",
        linewidth=2.5,
    )
    time_axis.plot(
        rk45_results["t"],
        rk45_results["predator"],
        label="Predator (RK45)",
        color="#d62728",
        linewidth=2.5,
    )
    time_axis.plot(
        euler_results["t"],
        euler_results["prey"],
        label="Prey (Euler)",
        color="#1f77b4",
        linestyle="--",
        linewidth=1.6,
        alpha=0.85,
    )
    time_axis.plot(
        euler_results["t"],
        euler_results["predator"],
        label="Predator (Euler)",
        color="#d62728",
        linestyle="--",
        linewidth=1.6,
        alpha=0.85,
    )
    time_axis.set_title("Lotka-Volterra Time Series", fontsize=14, fontweight="bold")
    time_axis.set_xlabel("Time")
    time_axis.set_ylabel("Population")
    time_axis.legend(frameon=True)
    time_axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.8)

    phase_axis = axes[1]
    phase_axis.plot(
        rk45_results["prey"],
        rk45_results["predator"],
        label="Phase Trajectory (RK45)",
        color="#2ca02c",
        linewidth=2.5,
    )
    phase_axis.plot(
        euler_results["prey"],
        euler_results["predator"],
        label="Phase Trajectory (Euler)",
        color="#9467bd",
        linestyle="--",
        linewidth=1.6,
        alpha=0.85,
    )

    prey_max = max(np.max(rk45_results["prey"]), np.max(euler_results["prey"])) * 1.1
    predator_max = max(np.max(rk45_results["predator"]), np.max(euler_results["predator"])) * 1.1

    prey_grid, predator_grid = np.meshgrid(
        np.linspace(0.0, prey_max, 20),
        np.linspace(0.0, predator_max, 20),
    )

    dprey = model.alpha * prey_grid - model.beta * prey_grid * predator_grid
    dpredator = model.delta * prey_grid * predator_grid - model.gamma * predator_grid
    magnitude = np.hypot(dprey, dpredator)
    magnitude[magnitude == 0.0] = 1.0

    phase_axis.quiver(
        prey_grid,
        predator_grid,
        dprey / magnitude,
        dpredator / magnitude,
        magnitude,
        cmap="viridis",
        alpha=0.75,
        pivot="mid",
    )
    phase_axis.set_title("Phase Plane with Direction Field", fontsize=14, fontweight="bold")
    phase_axis.set_xlabel("Prey Population")
    phase_axis.set_ylabel("Predator Population")
    phase_axis.legend(frameon=True, loc="upper right")
    phase_axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.8)

    figure.suptitle("Predator-Prey Population Dynamics Dashboard", fontsize=16, fontweight="bold")

    backend = plt.get_backend().lower()
    if "agg" in backend:
        figure.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Dashboard saved to: {output_path}")
        plt.close(figure)
    else:
        plt.show()


def print_summary(
    model: PredatorPreyModel,
    initial_state: Tuple[float, float],
    t_span: Tuple[float, float],
    step_size: float,
    metrics: Dict[str, float],
) -> None:
    """Print a concise scientific summary of the simulation results."""

    print("\nPredator-Prey Simulation Summary")
    print("=" * 40)
    print(
        "Model parameters: "
        f"alpha={model.alpha:.3f}, beta={model.beta:.3f}, "
        f"delta={model.delta:.3f}, gamma={model.gamma:.3f}"
    )
    print(
        "Initial state: "
        f"prey={initial_state[0]:.3f}, predator={initial_state[1]:.3f}; "
        f"time window=[{t_span[0]:.2f}, {t_span[1]:.2f}]"
    )
    print(f"Euler step size: {step_size:.4f}")
    print(
        f"RK45 prey peak: {metrics['prey_peak']:.3f} at t={metrics['prey_peak_time']:.3f}"
    )
    print(
        "RK45 predator peak: "
        f"{metrics['predator_peak']:.3f} at t={metrics['predator_peak_time']:.3f}"
    )
    print(
        "Final RK45 populations: "
        f"prey={metrics['final_prey_rk45']:.3f}, "
        f"predator={metrics['final_predator_rk45']:.3f}"
    )
    print(
        "Euler vs RK45 mean absolute error: "
        f"prey={metrics['prey_mae']:.4f}, predator={metrics['predator_mae']:.4f}"
    )
    print(
        "Euler vs RK45 maximum absolute error: "
        f"prey={metrics['prey_max_error']:.4f}, "
        f"predator={metrics['predator_max_error']:.4f}"
    )
    print(
        "Interpretation: the prey population expands first when predation pressure "
        "is moderate, followed by a delayed predator increase. The closed phase-plane "
        "orbit reflects the characteristic cyclic interaction predicted by the "
        "Lotka-Volterra framework."
    )


def main() -> None:
    """Run the predator-prey simulation with professional default settings."""

    model = PredatorPreyModel(alpha=1.1, beta=0.4, delta=0.1, gamma=0.4)
    initial_state = (10.0, 5.0)
    t_span = (0.0, 30.0)
    num_points = 1200
    step_size = (t_span[1] - t_span[0]) / (num_points - 1)

    rk45_results = model.solve_with_rk45(
        t_span=t_span,
        initial_state=initial_state,
        num_points=num_points,
    )

    euler_solver = EulerSolver(model)
    euler_results = euler_solver.solve(
        t_span=t_span,
        initial_state=initial_state,
        step_size=step_size,
    )

    metrics = compute_summary_metrics(rk45_results, euler_results)
    print_summary(model, initial_state, t_span, step_size, metrics)
    create_dashboard(model, rk45_results, euler_results)


if __name__ == "__main__":
    main()
