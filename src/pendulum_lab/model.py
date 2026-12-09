"""Point-mass pendulum; theta=0 down, theta=pi up. SI units throughout."""
from dataclasses import dataclass
import math

import numpy as np


def wrap(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


@dataclass(frozen=True)
class Plant:
    mass: float = 1.0
    length: float = 0.5
    damping: float = 0.1
    gravity: float = 9.81

    def __post_init__(self):
        vals = [self.mass, self.length, self.damping, self.gravity]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("Plant parameters must be finite")
        if min(self.mass, self.length, self.gravity) <= 0 or self.damping < 0:
            raise ValueError("Positive mass/length/gravity and nonnegative damping required")

    @property
    def inertia(self):
        return self.mass * self.length**2

    def rhs(self, x, u):
        x = np.asarray(x)
        return np.stack((np.broadcast_to(x[..., 1], np.broadcast_shapes(x[..., 1].shape, np.shape(u))),
                         (u - self.damping*x[..., 1] - self.mass*self.gravity*self.length*np.sin(x[..., 0])) / self.inertia), axis=-1)

    def step(self, x, u, dt):
        """Vectorized RK4 for offline transition construction."""
        x = np.asarray(x)
        k1 = self.rhs(x, u)
        k2 = self.rhs(x + dt*k1/2, u)
        k3 = self.rhs(x + dt*k2/2, u)
        k4 = self.rhs(x + dt*k3, u)
        return x + dt*(k1 + 2*k2 + 2*k3 + k4)/6

    def step_scalar(self, theta, omega, torque, dt):
        """Scalar RK4; evaluation uses smaller substeps than planning."""
        a = self.gravity / self.length
        b = self.damping / self.inertia
        c = torque / self.inertia
        k1 = c-b*omega-a*math.sin(theta)
        v2 = omega+dt*k1/2
        k2 = c-b*v2-a*math.sin(theta+dt*omega/2)
        v3 = omega+dt*k2/2
        k3 = c-b*v3-a*math.sin(theta+dt*v2/2)
        v4 = omega+dt*k3
        k4 = c-b*v4-a*math.sin(theta+dt*v3)
        return theta+dt*(omega+2*v2+2*v3+v4)/6, omega+dt*(k1+2*k2+2*k3+k4)/6

    def energy(self, x):
        x = np.asarray(x)
        return 0.5*self.inertia*x[..., 1]**2 + self.mass*self.gravity*self.length*(1-np.cos(x[..., 0]))


def lqr(plant=Plant(), q=(10.0, 1.0), r=0.1):
    """Solve the continuous CARE using its stable Hamiltonian subspace."""
    a = np.array([[0., 1.], [plant.gravity/plant.length, -plant.damping/plant.inertia]])
    b = np.array([[0.], [1/plant.inertia]])
    h = np.block([[a, -b@b.T/r], [-np.diag(q), -a.T]])
    eig, vec = np.linalg.eig(h)
    stable = vec[:, eig.real < 0]
    p = np.real(stable[2:] @ np.linalg.inv(stable[:2]))
    p = (p+p.T)/2
    return (b.T@p/r).ravel(), p
