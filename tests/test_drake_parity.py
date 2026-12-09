"""Optional numerical oracle. Skipped when Drake is not installed."""
import importlib.util
import unittest

import numpy as np

from pendulum_lab.model import Plant


@unittest.skipUnless(importlib.util.find_spec('pydrake'), 'Optional Drake dependency is not installed')
class DrakeParityTests(unittest.TestCase):
    def test_derivatives_match_explicit_parameters(self):
        from pydrake.examples import PendulumPlant
        drake = PendulumPlant()
        context = drake.CreateDefaultContext()
        p = Plant()
        parameters = drake.get_mutable_parameters(context)
        parameters.set_mass(p.mass); parameters.set_length(p.length)
        parameters.set_damping(p.damping); parameters.set_gravity(p.gravity)
        rng = np.random.default_rng(317)
        for _ in range(30):
            x = rng.uniform([-np.pi, -8], [np.pi, 8]); u = float(rng.uniform(-3, 3))
            context.SetContinuousState(x)
            drake.get_input_port(0).FixValue(context, [u])
            actual = drake.EvalTimeDerivatives(context).CopyToVector()
            np.testing.assert_allclose(actual, p.rhs(x, u), atol=1e-11)


if __name__ == '__main__':
    unittest.main()
