import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pendulum_lab.controllers import Controller, DelayPredictor
from pendulum_lab.experiments import design, paired_difference, select_models
from pendulum_lab.model import Plant, lqr, wrap
from pendulum_lab.simulation import Scenario, metrics, simulate
from pendulum_lab.value_iteration import Grid, ValuePolicy, interpolate, stencil, train


class PhysicsTests(unittest.TestCase):
    def test_equilibria_and_linearization(self):
        p = Plant()
        np.testing.assert_allclose(p.rhs([0., 0.], 0.), [0., 0.], atol=1e-14)
        np.testing.assert_allclose(p.rhs([np.pi, 0.], 0.), [0., 0.], atol=1e-14)
        slope = p.rhs([np.pi+1e-6, 0.], 0.)[1]/1e-6
        self.assertAlmostEqual(slope, p.gravity/p.length, places=6)

    def test_unforced_energy_conservation_and_damping(self):
        for damping in (0., .1):
            p = Plant(damping=damping); x = np.array([1., .2]); initial = p.energy(x)
            for _ in range(1000):
                x = p.step(x, 0., .002)
            if damping == 0:
                self.assertLess(abs(p.energy(x)-initial), 1e-8)
            else:
                self.assertLess(p.energy(x), initial)

    def test_scalar_vector_rk4_agreement_and_substep_convergence(self):
        p = Plant(); x = [1.2, -.7]
        np.testing.assert_allclose(p.step(x, 2., .02), p.step_scalar(*x, 2., .02), atol=1e-14)
        values = []
        for dt in (.04, .02, .01):
            xx = np.array(x)
            for _ in range(round(.4/dt)):
                xx = p.step(xx, 2., dt)
            values.append(xx)
        self.assertLess(np.linalg.norm(values[1]-values[2]), np.linalg.norm(values[0]-values[2])/8)

    def test_care_and_closed_loop_eigenvalues(self):
        p = Plant(); k, s = lqr(p)
        a = np.array([[0, 1], [p.gravity/p.length, -p.damping/p.inertia]])
        b = np.array([[0], [1/p.inertia]])
        residual = a.T@s+s@a-s@b@b.T@s/.1+np.diag([10., 1.])
        self.assertLess(np.max(abs(residual)), 1e-9)
        self.assertTrue(np.all(np.linalg.eigvals(a-b@k[None, :]).real < 0))

    def test_invalid_plant(self):
        for kwargs in ({"mass": 0}, {"length": -1}, {"damping": -1}, {"mass": float('nan')}):
            with self.assertRaises(ValueError):
                Plant(**kwargs)


class ValueIterationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = Grid(angles=32, velocities=33, actions=9, tolerance=1e-3)
        cls.policy = train(cls.grid)

    def test_periodic_seam_and_interpolation_partition(self):
        g = self.grid
        x = np.array([[-np.pi+1e-7, .3], [np.pi+1e-7, .3], [0., g.speed_limit]])
        lookup = stencil(g, x)
        np.testing.assert_allclose(sum(lookup[1]), 1., atol=1e-14)
        out = interpolate(np.cos(g.states[..., 0])+g.states[..., 1], lookup)
        self.assertAlmostEqual(out[0], out[1], places=12)
        self.assertAlmostEqual(out[2], 1+g.speed_limit, places=12)

    def test_convergence_periodicity_and_torque_bound(self):
        p = self.policy
        self.assertTrue(p.statistics['converged'])
        for x in ([0., 0.], [np.pi-.2, 1.], [-3., -5.]):
            self.assertLessEqual(abs(p.action(x)), p.grid.torque_limit)
            self.assertEqual(p.action(x), p.action([x[0]+2*np.pi, x[1]]))

    def test_minmax_value_dominates_nominal(self):
        p = train(self.grid, [Plant(), Plant(mass=1.4, length=.65)])
        # Both solvers have a finite tolerance, hence permit the residual bound.
        bound = 2*self.grid.tolerance/(1-self.grid.discount)
        self.assertGreaterEqual(float(np.min(p.values-self.policy.values)), -bound)

    def test_saved_policy_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'policy.npz'; self.policy.save(path)
            restored = ValuePolicy.load(path)
            np.testing.assert_array_equal(restored.values, self.policy.values)
            self.assertEqual(restored.action([.4, .2]), self.policy.action([.4, .2]))


class SimulationTests(unittest.TestCase):
    def test_energy_swingup_and_exact_rest_kick(self):
        tr = simulate(Controller('energy'))
        self.assertNotEqual(tr['command'][0], 0.)
        self.assertTrue(tr['metrics']['success'])
        self.assertLessEqual(np.max(abs(tr['applied'])), 3.)

    def test_delay_is_applied_to_actual_command(self):
        tr = simulate(Controller('energy'), Scenario(delay_steps=2), duration=1.)
        np.testing.assert_array_equal(tr['applied'][:2], [0., 0.])
        np.testing.assert_allclose(tr['applied'][2:], tr['command'][:-2])

    def test_pass_through_target_does_not_count_as_success(self):
        t = np.arange(101)*.02; x = np.zeros((101, 2)); x[50:, 0] = np.pi
        x[-1, 0] = 0.
        self.assertFalse(metrics(t, x, np.zeros(100), 3.)['success'])

    def test_noise_reproducibility(self):
        s = Scenario(noise_theta=.02, noise_omega=.05, seed=17)
        a, b = [simulate(Controller('energy'), s, duration=1.) for _ in range(2)]
        np.testing.assert_array_equal(a['x'], b['x'])

    def test_predictor_zero_delay_and_pending_queue(self):
        base = Controller('energy')
        wrapped = DelayPredictor(Controller('energy'), 0)
        for x in ([0., 0.], [.2, .7], [np.pi-.1, .1]):
            self.assertEqual(base.action(x), wrapped.action(x))
        delayed = DelayPredictor(Controller('energy'), 2)
        command = delayed.action([0., 0.])
        self.assertEqual(list(delayed.pending), [0., command])
        delayed.reset()
        self.assertEqual(list(delayed.pending), [0., 0.])

    def test_known_delay_predictor_recovers_local_stability(self):
        case = Scenario(initial=(np.pi-.1, 0.), delay_steps=6)
        a = simulate(Controller('lqr'), case, duration=4.)
        b = simulate(DelayPredictor(Controller('lqr'), 6), case, duration=4.)
        self.assertFalse(a['metrics']['success'])
        self.assertTrue(b['metrics']['success'])

    def test_out_of_domain_fallback(self):
        p = train(Grid(angles=24, velocities=25, actions=7))
        c = Controller('value', p)
        self.assertTrue(np.isfinite(c.action([0., 11.])))
        self.assertEqual(c.ood_steps, 1)


class ExperimentTests(unittest.TestCase):
    def test_design_split_reproducibility_and_serialization(self):
        mining, holdout = design(42, True)
        m2, h2 = design(42, True)
        self.assertEqual(mining, m2); self.assertEqual(holdout, h2)
        self.assertTrue(set(s.name for s in mining).isdisjoint(s.name for s in holdout))
        self.assertEqual(Scenario.from_dict(json.loads(json.dumps(holdout[0].to_dict()))), holdout[0])
        rows = [{"scenario": s.name, "success": False, "terminal_rms_rad": i, "quadratic_cost": i} for i, s in enumerate(mining)]
        models, selected = select_models(mining, rows)
        self.assertTrue(set(selected).issubset(s.name for s in mining))
        self.assertEqual(models[0], Plant())

    def test_pairing_uses_scenario_names(self):
        rows = [{"controller": "a", "scenario": "x", "success": False},
                {"controller": "a", "scenario": "y", "success": True},
                {"controller": "b", "scenario": "y", "success": False},
                {"controller": "b", "scenario": "x", "success": True}]
        result = paired_difference(rows, 'a', 'b')
        self.assertEqual(result['rescued'], 1); self.assertEqual(result['regressed'], 1)
        self.assertEqual(result['delta_success_rate'], 0.)
        self.assertEqual(result['mcnemar_exact_two_sided_p'], 1.)


if __name__ == '__main__':
    unittest.main()
