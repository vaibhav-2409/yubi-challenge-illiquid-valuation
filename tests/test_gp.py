import numpy as np
import pytest

from yubivaluation.gp import GaussianProcessRegressor


def test_gp_recovers_smooth_function():
    rng = np.random.default_rng(0)
    X = np.linspace(-3, 3, 40)[:, None]
    y = np.sin(X).ravel() + rng.normal(0, 0.05, size=40)
    gp = GaussianProcessRegressor().fit(X, y)
    Xt = np.linspace(-2.5, 2.5, 20)[:, None]
    mu, std = gp.predict(Xt)
    assert np.sqrt(np.mean((mu - np.sin(Xt).ravel()) ** 2)) < 0.1
    assert np.all(std > 0)


def test_uncertainty_grows_away_from_data():
    """Invariant: predictive variance is larger in extrapolation regions."""
    X = np.linspace(-2, 2, 30)[:, None]
    y = (0.5 * X.ravel())
    gp = GaussianProcessRegressor().fit(X, y)
    _, std_in = gp.predict(np.array([[0.0]]))
    _, std_out = gp.predict(np.array([[8.0]]))
    assert std_out[0] > std_in[0]


def test_determinism():
    X = np.linspace(0, 1, 25)[:, None]
    y = np.cos(3 * X).ravel()
    mu1, s1 = GaussianProcessRegressor().fit(X, y).predict(X)
    mu2, s2 = GaussianProcessRegressor().fit(X, y).predict(X)
    assert np.allclose(mu1, mu2) and np.allclose(s1, s2)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        GaussianProcessRegressor().predict(np.array([[0.0]]))
