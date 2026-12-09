"""Sample-and-hold simulation, separate from the planning transition grid."""
from collections import deque
from dataclasses import asdict, dataclass, field
import math
from time import perf_counter_ns

import numpy as np

from .controllers import error
from .model import Plant


@dataclass(frozen=True)
class Scenario:
    name: str = "nominal"
    plant: Plant = field(default_factory=Plant)
    initial: tuple = (0.0, 0.0)
    delay_steps: int = 0
    noise_theta: float = 0.0
    noise_omega: float = 0.0
    pulse_torque: float = 0.0
    pulse_start: float = 4.0
    pulse_duration: float = 0.16
    actuator_scale: float = 1.0
    seed: int = 0

    def __post_init__(self):
        if self.delay_steps < 0 or int(self.delay_steps) != self.delay_steps:
            raise ValueError("Delay must be a nonnegative integer")
        if min(self.noise_theta, self.noise_omega, self.pulse_duration) < 0 or self.actuator_scale <= 0:
            raise ValueError("Invalid scenario scales")
        if len(self.initial) != 2 or not np.isfinite(self.initial).all():
            raise ValueError("Finite 2D initial condition required")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        d = dict(data)
        d["plant"] = Plant(**d["plant"])
        d["initial"] = tuple(d["initial"])
        return cls(**d)


def metrics(t, x, applied, limit, hold_seconds=1.0):
    e = np.array([error(v) for v in x[:, 0]])
    dt = t[1]-t[0]
    inside = (np.abs(e) < 0.15) & (np.abs(x[:, 1]) < 0.3)
    hold = int(math.ceil(hold_seconds/dt))
    last_bad = np.flatnonzero(~inside)
    start = int(last_bad[-1]+1) if len(last_bad) else 0
    success = start <= len(t)-1-hold
    return {
        "success": bool(success),
        "settling_time_s": float(t[start]) if success else None,
        "final_error_rad": float(abs(e[-1])),
        "terminal_rms_rad": float(np.sqrt(np.mean(e[-hold:]**2))),
        "effort_nm2_s": float(np.sum(applied**2)*dt),
        "torque_variation_nm": float(np.sum(np.abs(np.diff(applied)))),
        "saturation_fraction": float(np.mean(np.abs(applied) >= 0.99*limit)),
        "peak_speed_rad_s": float(np.max(np.abs(x[:, 1]))),
        "quadratic_cost": float(np.sum(10*e[:-1]**2+x[:-1, 1]**2+0.1*applied**2)*dt),
    }


def simulate(controller, scenario=Scenario(), duration=10., dt=0.02, substeps=4, measure_latency=False):
    if duration < 1 or dt <= 0 or substeps < 1 or int(substeps) != substeps:
        raise ValueError("Need duration >=1s, positive dt and integer substeps")
    n = round(duration/dt)
    if not math.isclose(n*dt, duration, abs_tol=1e-10):
        raise ValueError("Duration must be an integer multiple of dt")
    controller.reset()
    rng = np.random.default_rng(scenario.seed)
    t = np.arange(n+1)*dt
    states = np.zeros((n+1, 2)); states[0] = scenario.initial
    commands = np.zeros(n); applied = np.zeros(n); external = np.zeros(n)
    queue = deque([0.0]*scenario.delay_steps)
    timings = []
    for i in range(n):
        measured = states[i]+rng.normal(size=2)*[scenario.noise_theta, scenario.noise_omega]
        start = perf_counter_ns() if measure_latency else 0
        command = controller.action(measured)
        if measure_latency:
            timings.append((perf_counter_ns()-start)/1000)
        commands[i] = command
        queue.append(command)
        applied[i] = float(np.clip(queue.popleft()*scenario.actuator_scale, -controller.limit, controller.limit))
        theta, omega = states[i]
        for k in range(substeps):
            now = t[i]+k*dt/substeps
            pulse = scenario.pulse_torque if scenario.pulse_start <= now < scenario.pulse_start+scenario.pulse_duration else 0.
            external[i] += pulse/substeps
            theta, omega = scenario.plant.step_scalar(theta, omega, applied[i]+pulse, dt/substeps)
        states[i+1] = theta, omega
    result = metrics(t, states, applied, controller.limit)
    result.update(ood_fraction=controller.ood_steps/n, local_fraction=controller.local_steps/n)
    if timings:
        result.update(action_p50_us=float(np.percentile(timings, 50)), action_p95_us=float(np.percentile(timings, 95)))
    return {"t": t, "x": states, "command": commands, "applied": applied, "external": external, "metrics": result}
