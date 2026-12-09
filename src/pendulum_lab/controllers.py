"""Shared local stabilizer keeps comparisons focused on swing-up policies."""
import math
from collections import deque

import numpy as np

from .model import Plant, lqr


def error(theta):
    return (theta % (2*math.pi))-math.pi


class Controller:
    def __init__(self, kind, policy=None, torque_limit=3.0, local=True):
        if kind not in ("lqr", "energy", "value") or (kind == "value" and policy is None):
            raise ValueError("Unknown controller or missing value policy")
        self.kind, self.policy, self.limit, self.local = kind, policy, torque_limit, local
        self.plant = Plant()
        self.k, _ = lqr(self.plant)
        self.reset()

    def reset(self):
        self.balance = False
        self.ood_steps = 0
        self.local_steps = 0

    def action(self, x):
        theta, omega = x
        e = error(theta)
        # Hysteresis: do not chatter between energy control and local LQR.
        if self.local:
            if self.balance:
                self.balance = abs(e) < 0.65 and abs(omega) < 3.0
            else:
                self.balance = abs(e) < 0.28 and abs(omega) < 1.8
        if self.kind == "lqr" or self.balance:
            self.local_steps += 1
            torque = -self.k @ np.array([e, omega])
        elif self.kind == "value" and abs(omega) <= self.policy.grid.speed_limit:
            torque = self.policy.action(x)
        else:
            if self.kind == "value":
                self.ood_steps += 1
            target = 2*self.plant.mass*self.plant.gravity*self.plant.length
            energy = 0.5*self.plant.inertia*omega**2+self.plant.mass*self.plant.gravity*self.plant.length*(1-math.cos(theta))
            torque = 1.5*(target-energy)*omega+self.plant.damping*omega
            # Energy shaping cannot leave the exact down/rest state without a kick.
            if abs(omega) < 0.05 and energy < 0.1*target:
                torque = self.limit
        return float(np.clip(torque, -self.limit, self.limit))


class DelayPredictor:
    """Predict the state when the newly issued command reaches the actuator.

    Assumes a known fixed integer command delay and a FIFO initially filled
    with zero torque. Uses measured state, nominal dynamics, and own command
    history only. No access to the true plant parameters or future states.
    """
    def __init__(self, controller, delay_steps, dt=0.02, plant=Plant()):
        if delay_steps < 0 or int(delay_steps) != delay_steps or dt <= 0:
            raise ValueError("Need known nonnegative integer delay and positive dt")
        self.base = controller
        self.delay_steps, self.dt, self.plant = delay_steps, dt, plant
        self.limit = controller.limit
        self.reset()

    @property
    def ood_steps(self):
        return self.base.ood_steps

    @property
    def local_steps(self):
        return self.base.local_steps

    def reset(self):
        self.base.reset()
        self.pending = deque([0.0]*self.delay_steps)

    def action(self, measured):
        theta, omega = measured
        for torque in self.pending:
            for _ in range(4):
                theta, omega = self.plant.step_scalar(theta, omega, torque, self.dt/4)
        command = self.base.action((theta, omega))
        if self.delay_steps:
            self.pending.append(command)
            self.pending.popleft()
        return command
