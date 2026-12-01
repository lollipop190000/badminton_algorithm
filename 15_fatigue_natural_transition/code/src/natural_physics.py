"""Mechanism calculations. Parameters are explicit, never inferred from match spread."""
import numpy as np
from scipy.special import expit, ndtr
from scipy.stats import multivariate_normal, multivariate_t
from scipy.integrate import solve_ivp

X_EDGES = np.array([-2.59, -2.59 + 5.18 / 6, 0., 2.59 - 5.18 / 6, 2.59])
Y_EDGES = np.array([-3.35, -3.35 + 6.7 / 6, 0., 3.35 - 6.7 / 6, 3.35])


def workload_update(value, energy, dt, tau):
    """Exact F'=P-F/tau, F in J/kg, P in W/kg. Not measured fatigue."""
    if tau <= 0 or dt < 0 or energy < 0 or value < 0:
        raise ValueError('Positive tau and nonnegative time/energy/state required')
    if dt == 0:
        if energy != 0:
            raise ValueError('Nonzero interval energy has no finite power at dt=0')
        return float(value)
    u = dt / tau
    return float(value * np.exp(-u) + energy * (-np.expm1(-u)) / u)


def required_time(distance, acceleration, speed, reaction, reach=0.):
    """Rest-start straight-line minimum time, explicit simplified scenario."""
    if acceleration <= 0 or speed <= 0 or reaction < 0 or reach < 0 or np.any(np.asarray(distance) < 0):
        raise ValueError('Invalid kinematic parameters')
    d = np.maximum(0., np.asarray(distance) - reach)
    dc = speed ** 2 / (2 * acceleration)
    return reaction + np.where(d <= dc, np.sqrt(2 * d / acceleration),
                               d / speed + speed / (2 * acceleration))


def reception_probability(distance, available_time, acceleration, speed, reaction, sigma_time, reach=0.):
    if sigma_time <= 0 or np.any(np.asarray(available_time) < 0):
        raise ValueError('Invalid available time or time uncertainty')
    return expit((np.asarray(available_time) - required_time(distance, acceleration, speed, reaction, reach)) / sigma_time)


def zone_probabilities(mean, covariance, covariance_multiplier=1., family='gaussian', df=5):
    """16 in-court masses plus OUT. epsilon multiplies variance; SD scales sqrt(epsilon)."""
    mean, cov = np.asarray(mean, float), np.asarray(covariance, float) * covariance_multiplier
    if mean.shape != (2,) or cov.shape != (2, 2) or covariance_multiplier <= 0:
        raise ValueError('Invalid distribution dimensions/scale')
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(cov)):
        raise ValueError('Nonfinite distribution')
    if not np.allclose(cov, cov.T) or np.linalg.eigvalsh(cov).min() <= 0:
        raise ValueError('Positive definite covariance required')
    if family == 'gaussian' and abs(cov[0, 1]) < 1e-14:
        px = np.diff(ndtr((X_EDGES - mean[0]) / np.sqrt(cov[0, 0])))
        py = np.diff(ndtr((Y_EDGES - mean[1]) / np.sqrt(cov[1, 1])))
        mass = np.outer(py, px).ravel()
    else:
        if family == 'gaussian':
            dist = multivariate_normal(mean=mean, cov=cov)
        elif family == 'student_t' and df > 2:
            # Student-t shape != covariance: Var = shape*df/(df-2).
            dist = multivariate_t(loc=mean, shape=cov * (df - 2) / df, df=df)
        else:
            raise ValueError('Unknown family or nonfinite-variance Student t')
        mass = []
        for lo_y, hi_y in zip(Y_EDGES[:-1], Y_EDGES[1:]):
            for lo_x, hi_x in zip(X_EDGES[:-1], X_EDGES[1:]):
                mass.append(dist.cdf([hi_x, hi_y], lower_limit=[lo_x, lo_y],
                                     **({'rng': np.random.default_rng(20261201)} if family == 'gaussian' else {'random_state': np.random.default_rng(20261201)})))
        mass = np.asarray(mass)
    if mass.min() < -1e-8 or mass.sum() > 1 + 1e-7:
        raise ArithmeticError('Invalid integrated probability mass')
    mass = np.maximum(mass, 0.)
    return np.r_[mass, max(0., 1 - mass.sum())]


def integrate_events(net_error, zone_mass, reach_probability, out_intercept_probability=0., out_receive_kernel=None):
    """L,W,Q with possible OUT-bound interception, no second-counted next-shot error."""
    g, r = np.asarray(zone_mass, float), np.asarray(reach_probability, float)
    if g.shape != (17,) or r.shape != (16,) or not np.isclose(g.sum(), 1., atol=1e-10):
        raise ValueError('Invalid zone mass/reception shape')
    if min(g.min(), r.min(), net_error, out_intercept_probability) < 0 or max(r.max(), net_error, out_intercept_probability) > 1:
        raise ValueError('Probabilities outside unit interval')
    q = (1 - net_error) * g[:16] * r
    if out_intercept_probability:
        k = np.asarray(out_receive_kernel, float)
        if k.shape != (16,) or (k < 0).any() or not np.isclose(k.sum(), 1.):
            raise ValueError('OUT interception needs a normalized observed-reception kernel')
        q += (1 - net_error) * g[16] * out_intercept_probability * k
    loss = net_error + (1 - net_error) * g[16] * (1 - out_intercept_probability)
    win = (1 - net_error) * np.sum(g[:16] * (1 - r))
    return float(loss), float(win), q


def shuttle_flight(position, velocity, mass, drag_coefficient, area, air_density, gravity=9.81):
    """3D quadratic drag; input trajectory and aerodynamic parameters remain explicit."""
    if min(mass, area, drag_coefficient, air_density, gravity) <= 0:
        raise ValueError('Positive physical parameters required')
    z0 = np.r_[position, velocity].astype(float)
    if z0.shape != (6,) or z0[2] <= 0:
        raise ValueError('A positive initial height and 3D vectors are required')
    k = air_density * drag_coefficient * area / (2 * mass)
    def rhs(t, z):
        v = z[3:]
        return np.r_[v, -k * np.linalg.norm(v) * v + [0., 0., -gravity]]
    def ground(t, z):
        return z[2]
    ground.terminal, ground.direction = True, -1
    sol = solve_ivp(rhs, (0., 30.), z0, events=ground, rtol=1e-9, atol=1e-11, max_step=.02)
    if not sol.t_events[0].size:
        raise ArithmeticError('Flight did not reach ground; no fabricated landing')
    return sol.t, sol.y.T
