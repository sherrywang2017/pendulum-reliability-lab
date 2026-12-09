# Model, algorithms, and experimental interpretation

## Physical model and conventions

The plant is a point mass at the end of a massless rod. θ = 0 is down; θ = π is upright. States and measurements use radians and rad/s. The angle is allowed to accumulate in simulation; periodic error is used for control and metrics.

| Parameter | Nominal value | Units |
| --- | ---: | --- |
| Mass m | 1 | kg |
| Length l | 0.5 | m |
| Viscous damping b | 0.1 | N·m·s/rad |
| Gravity g | 9.81 | m/s² |
| Inertia I = ml² | 0.25 | kg·m² |
| Commanded torque limit | ±3 | N·m |

These are explicit project parameters, not a dependence on an unspecified installed Drake default.

```text
θ̇ = ω
ω̇ = (u − bω − mgl sin θ) / (ml²)
e = wrap(θ − π), in [−π, π)
E = ½ml²ω² + mgl(1 − cos θ)
E* = 2mgl
```

Energy shaping uses `u = 1.5(E* − E)ω + bω`, clipped to the common torque limit. Since `Ė = (u − bω)ω`, this injects/removes energy in the intended direction on the nominal unsaturated model. A positive kick leaves the exact down/rest equilibrium. Saturation, model mismatch, and switching mean this is not a proof of global convergence.

The upright linearization has A = [[0, 1], [g/l, −b/(ml²)]] and B = [0, 1/(ml²)]ᵀ. Continuous LQR uses Q = diag(10, 1), R = 0.1; its CARE is solved through the stable Hamiltonian subspace. Unit tests check the CARE residual and closed-loop eigenvalues.

## Shared hybrid architecture

All main policies use the same nominal LQR. Enter local balance when |e| < 0.28 rad and |ω| < 1.8 rad/s; exit when |e| ≥ 0.65 rad or |ω| ≥ 3 rad/s. The hysteresis state resets between scenarios.

Outside local balance, value-based controllers choose among discrete actions by online Bellman lookahead. They do not interpolate the signed action table, which could cancel opposite actions across a switching surface. Above the velocity grid, the controller records an out-of-domain event and uses energy shaping. State observations, not true parameters, enter the controller.

The same value functions are evaluated without the LQR on the first 16 holdout cases. This ablation attributes local accuracy and reduced chatter to the stabilizer rather than silently crediting the VI formulation for both.

## Fitted value iteration

Full grid: 80 periodic angle samples in [−π, π), 81 velocity samples in [−10, 10], and 17 actions in [−3, 3]. The velocity and action grids include zero. Planning time step h = 0.06 s; discount γ = 0.99. Planning uses vectorized RK4 and bilinear interpolation, periodic in angle.

```text
Nominal: T(V)(x) = minᵤ [h c(x,u) + γ V̂(Fₚ(x,u))]
Min-max: T(V)(x) = minᵤ [h c(x,u) + γ maxₚ∈P V̂(Fₚ(x,u))]
```

Velocity interpolation clips at the finite grid edge. To discourage exploiting that clipping, a transition outside the speed range adds `100(max(|ωnext| − 10, 0))²` inside the discounted continuation term. This is a numerical boundary treatment, not a physical state constraint or proof that trajectories stay in the grid. The operator, including this term, is used consistently in training and online lookahead.

Quadratic stage cost is `10e² + ω² + 0.1u²`. Approximate minimum-time mode preserves the coursework's two-region idea:

| Region | Stage cost |
| --- | --- |
| abs(e) < 0.15 and abs(ω) < 0.2 | 5e² + ω² + 0.001u² |
| Elsewhere | 1 + 0.05e² + 0.01ω² + 0.001u² |

This discounted, regularized objective is **not** exact shortest-time control, and the goal is not made an absorbing terminal region.

Iteration begins at V = 0 and stops at a sup-norm update tolerance of 0.0002 or 1800 updates. The Bellman residual is recomputed at the returned V. For the finite numerical discounted operator, residual/(1 − γ) bounds value error to that operator's fixed point. It does not bound error relative to the continuous plant or prove closed-loop stability. Convergence flags and measured times are recorded rather than hidden.

The min-max model may change at each planning step, whereas each evaluation plant is fixed throughout a rollout. This stepwise adversary is conservative. A finite set P does not certify every point in a continuous parameter box.

## Failure-guided model selection

Independent mining stream: 48 models with m ∼ U(0.55, 1.65) kg, l ∼ U(0.30, 0.75) m, b ∼ U(0.03, 0.30) N·m·s/rad. All mining rollouts begin at down/rest; only model error is varied here.

Rank nominal rollouts lexicographically by failure, final-second angle RMS, then undiscounted quadratic cost. Starting with the nominal model, add up to 3 models whose distance to already selected models is >0.3 in the scaled vector [m/1 kg, l/0.5 m, b/0.1 N·m·s/rad]. The scale choice is heuristic and documented; it is not a learned uncertainty geometry.

The equal-size predefined comparator uses nominal parameters plus three explicit combinations: (0.55, 0.30, 0.03), (1.65, 0.75, 0.30), and (1.65, 0.30, 0.30), in (kg, m, N·m·s/rad). This is not an exhaustive box-corner model, a tuned optimum, or a complete ablation of all selection strategies. Equal-budget random selection and repeated seeds remain future work.

The saved model-selection file lists the exact sampled cases. All policies are trained once. There is no holdout-guided retraining or manual parameter correction after inspection.

## Evaluation design

Holdout uses an independent RNG child stream, the same physical parameter distributions, θ₀ ∼ U(−π, π), and ω₀ ∼ U(−3, 3). Thus mining and holdout have different initial-state coverage, but their model-error distributions match. The 80 holdout draws are not evidence about arbitrary out-of-distribution plants.

Each policy receives the same cases. Evaluation runs for 10 s with 20 ms zero-order-held commands and 4 RK4 integration substeps per control period (5 ms each). This differs from the 60 ms planning step, reducing dependence on the planner's own discretization. A separate 4→8-substep refinement holds the control sample period fixed.

Operational diagnostics include known fixed delays 20/40/80/120 ms, Gaussian sensor noise (σθ = 0.02 rad, σω = 0.08 rad/s), a 3 N·m external pulse at 4 s lasting 0.16 s, 0.65 actuator scaling, a combined case, and an initial velocity outside the grid. External disturbance torque is separate from the clipped motor torque; the total motor-plus-disturbance torque can exceed the motor limit.

These 10 intentionally different cases are a diagnostic checklist. Their aggregate count is not a population success probability; per-case results are the useful output.

## Measurements and statistics

| Metric | Definition / limitation |
| --- | --- |
| Success | Final ≥1 s entirely within abs(e) < 0.15, abs(ω) < 0.3 |
| Settling time | Start of the final uninterrupted in-tolerance suffix, if ≥1 s |
| Final-second RMS | RMS of angle error over the last 1 s |
| Effort | Rectangular integral of actually applied motor torque squared |
| Saturation | Fraction of actual motor torque samples ≥99% of 3 N·m |
| Torque variation | Sum of absolute changes of applied torque; not divided by time |
| Evaluation cost | Integral of 10e² + ω² + 0.1u² over all intervals, including failures |
| Action timing | Python wall-clock p50/p95 during one nominal trajectory; includes local-LQR steps, not hard-real-time evidence |

Wilson intervals summarize per-controller holdout success proportions. Paired bootstrap resamples whole scenarios (5000 samples, fixed analysis seed). Exact two-sided McNemar/binomial testing examines discordant success outcomes. With only 4 discordant cases, a bootstrap interval can be optimistic; the reported exact p = 0.125 prevents a significance claim based on that interval alone. Cost improvements are descriptive; no confirmatory inference was pre-registered.

The representative trajectory is selected after evaluation, prioritizing a rescued failure, then terminal-RMS improvement. It is explicitly labeled as selected, and all holdout outcomes remain available.

## Delay predictor

The predictor assumes the fixed command delay is known as d integer sample periods and the initial FIFO contains zeros. At time k, the observed state is advanced through the d pending commands using nominal dynamics; the underlying controller computes a command for that predicted arrival state. The new command then enters the FIFO.

```text
measured xₖ + known pending commands → nominal forward rollout → predicted xₖ₊d
predicted xₖ₊d → existing hybrid controller → command uₖ
```

No ground-truth plant parameters, future noise, or future states enter the predictor. The follow-up diagnostic tests delays 0/20/40/80/120/160/200 ms on the nominal plant and on a noisy mismatched plant (m = 1.3, l = 0.6, b = 0.18). It was added after observing delay failure and is labeled accordingly. A parameter-error adversary and a fixed-delay predictor solve different parts of the engineering problem.

## Current limits

One seed, finite samples, two state dimensions, ideal state availability with optional noise, no actuator dynamics beyond scale/delay, no rate limit, no dry friction, no hardware measurements, no formal region-of-attraction certificate. Unknown delay, jitter, inaccurate queue initialization, and packet loss violate the predictor assumptions. No safety claim is made for physical deployment.
