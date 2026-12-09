"""Periodic bilinear fitted VI, with optional min-max model ensembles.

The adversary can change its model at every planning step. This is more
conservative than the fixed unknown plant used in evaluation.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .model import Plant, wrap


@dataclass(frozen=True)
class Grid:
    angles: int = 80
    velocities: int = 81
    actions: int = 17
    speed_limit: float = 10.0
    torque_limit: float = 3.0
    dt: float = 0.06
    discount: float = 0.99
    tolerance: float = 2e-4
    max_iterations: int = 1800

    def __post_init__(self):
        if self.angles < 8 or self.velocities < 5 or self.actions < 3:
            raise ValueError("Grid too small")
        if self.velocities % 2 != 1 or self.actions % 2 != 1:
            raise ValueError("Velocity and action grids must include zero (odd sizes)")
        if min(self.speed_limit, self.torque_limit, self.dt, self.tolerance) <= 0:
            raise ValueError("Positive grid scales required")
        if not 0 < self.discount < 1 or self.max_iterations < 1:
            raise ValueError("Discount must be in (0,1); positive iteration limit required")

    @property
    def axes(self):
        return (np.linspace(-np.pi, np.pi, self.angles, endpoint=False),
                np.linspace(-self.speed_limit, self.speed_limit, self.velocities))

    @property
    def inputs(self):
        return np.linspace(-self.torque_limit, self.torque_limit, self.actions)

    @property
    def states(self):
        a, v = np.meshgrid(*self.axes, indexing="ij")
        return np.stack((a, v), axis=-1)


def stencil(grid, states):
    """Periodic theta, clipped velocity. Caller must penalize speed overflow."""
    p = (wrap(states[..., 0])+np.pi)*grid.angles/(2*np.pi)
    p = np.mod(p, grid.angles)
    v = np.clip((states[..., 1]+grid.speed_limit)*(grid.velocities-1)/(2*grid.speed_limit), 0, grid.velocities-1)
    i = np.floor(p).astype(int) % grid.angles
    j = np.minimum(np.floor(v).astype(int), grid.velocities-2)
    a, b = p-np.floor(p), v-j
    indices = (i*grid.velocities+j, ((i+1) % grid.angles)*grid.velocities+j,
               i*grid.velocities+j+1, ((i+1) % grid.angles)*grid.velocities+j+1)
    weights = ((1-a)*(1-b), a*(1-b), (1-a)*b, a*b)
    return indices, weights


def interpolate(values, lookup):
    ids, weights = lookup
    flat = values.ravel()
    return sum(flat[i]*w for i, w in zip(ids, weights))


def stage_cost(x, u, mode):
    e = wrap(x[..., 0]-np.pi)
    v = x[..., 1]
    if mode == "quadratic":
        return 10*e**2 + v**2 + 0.1*u**2
    if mode == "min_time":
        inside = (np.abs(e) < 0.15) & (np.abs(v) < 0.2)
        return np.where(inside, 5*e**2+v**2+0.001*u**2,
                        1+0.05*e**2+0.01*v**2+0.001*u**2)
    raise ValueError(f"Unknown cost {mode}")


class ValuePolicy:
    def __init__(self, grid, models, mode, values, statistics=None):
        self.grid, self.models, self.mode = grid, tuple(models), mode
        self.values = np.asarray(values, dtype=float)
        if self.values.shape != (grid.angles, grid.velocities) or not np.isfinite(self.values).all():
            raise ValueError("Invalid value array")
        self.statistics = statistics or {}

    def q(self, states):
        x = np.asarray(states)[..., None, :]
        u = self.grid.inputs
        worst = None
        for plant in self.models:
            nxt = plant.step(x, u, self.grid.dt)
            overflow = np.maximum(np.abs(nxt[..., 1])-self.grid.speed_limit, 0)
            candidate = interpolate(self.values, stencil(self.grid, nxt)) + 100*overflow**2
            worst = candidate if worst is None else np.maximum(worst, candidate)
        return self.grid.dt*stage_cost(x, u, self.mode)+self.grid.discount*worst

    def action(self, x):
        return float(self.grid.inputs[np.argmin(self.q(x))])

    def save(self, path):
        meta = {"grid": asdict(self.grid), "models": [asdict(p) for p in self.models],
                "mode": self.mode, "statistics": self.statistics}
        np.savez_compressed(path, values=self.values, metadata=json.dumps(meta))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            m = json.loads(str(data["metadata"]))
            return cls(Grid(**m["grid"]), [Plant(**p) for p in m["models"]], m["mode"], data["values"], m["statistics"])


def train(grid=Grid(), models=(Plant(),), mode="quadratic"):
    if not models:
        raise ValueError("At least one model required")
    start = perf_counter()
    x = grid.states[..., None, :]
    u = grid.inputs
    transitions = []
    for plant in models:
        nxt = plant.step(x, u, grid.dt)
        overflow = np.maximum(np.abs(nxt[..., 1])-grid.speed_limit, 0)
        transitions.append((stencil(grid, nxt), 100*overflow**2))
    running = grid.dt*stage_cost(x, u, mode)
    values = np.zeros((grid.angles, grid.velocities))
    history = []
    for iteration in range(1, grid.max_iterations+1):
        worst = None
        for lookup, penalty in transitions:
            candidate = interpolate(values, lookup)+penalty
            worst = candidate if worst is None else np.maximum(worst, candidate)
        new = np.min(running+grid.discount*worst, axis=-1)
        residual = float(np.max(np.abs(new-values)))
        history.append(residual)
        values = new
        if residual < grid.tolerance:
            break
    # Report residual at the returned V, not only the preceding update.
    policy = ValuePolicy(grid, models, mode, values)
    bellman_residual = float(np.max(np.abs(np.min(policy.q(grid.states), axis=-1)-values)))
    policy.statistics = {"iterations": iteration, "converged": bellman_residual < grid.tolerance,
                         "bellman_residual": bellman_residual, "seconds": perf_counter()-start,
                         "residual_history": history,
                         "value_error_bound_discrete_operator": bellman_residual/(1-grid.discount)}
    return policy
