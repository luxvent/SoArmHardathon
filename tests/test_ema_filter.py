import math

import numpy as np
import pytest

from soarmhardathon.ema_filter import EMAFilter, ema_filter


def test_invalid_alpha_raises():
    for bad in (0.0, -0.1, 1.1):
        with pytest.raises(ValueError):
            EMAFilter(bad)


def test_first_sample_passes_through():
    f = EMAFilter(0.5)
    assert f.state is None
    assert f.update(10.0) == 10.0
    assert f.state == 10.0


def test_scalar_step_response():
    f = EMAFilter(0.5)
    f.update(0.0)
    # step from 0 to 10: y1 = 5, y2 = 7.5, y3 = 8.75
    assert f.update(10.0) == pytest.approx(5.0)
    assert f.update(10.0) == pytest.approx(7.5)
    assert f.update(10.0) == pytest.approx(8.75)


def test_alpha_one_is_passthrough():
    f = EMAFilter(1.0)
    f.update(3.0)
    assert f.update(42.0) == 42.0


def test_converges_to_constant_input():
    f = EMAFilter(0.2)
    f.update(0.0)
    for _ in range(200):
        out = f.update(7.5)
    assert out == pytest.approx(7.5, abs=1e-6)


def test_matches_reference_recursion():
    rng = np.random.default_rng(0)
    xs = rng.normal(size=50)
    alpha = 0.3
    out = ema_filter(xs, alpha)
    expected = xs[0]
    assert out[0] == pytest.approx(expected)
    for i in range(1, len(xs)):
        expected = alpha * xs[i] + (1 - alpha) * expected
        assert out[i] == pytest.approx(expected)


def test_vector_input():
    f = EMAFilter(0.5)
    first = f.update(np.array([0.0, 10.0]))
    np.testing.assert_allclose(first, [0.0, 10.0])
    second = f.update(np.array([2.0, 20.0]))
    np.testing.assert_allclose(second, [1.0, 15.0])


def test_reset_clears_state():
    f = EMAFilter(0.5)
    f.update(5.0)
    f.reset()
    assert f.state is None
    assert f.update(1.0) == 1.0


def test_batch_matches_online():
    rng = np.random.default_rng(1)
    xs = rng.normal(size=(20, 3))
    online = EMAFilter(0.25)
    online_out = [online.update(x) for x in xs]
    batch_out = ema_filter(xs, 0.25)
    np.testing.assert_allclose(online_out, batch_out)


def test_empty_batch_returns_empty():
    out = ema_filter(np.empty((0, 4)), 0.5)
    assert out.shape == (0, 4)


def test_reduces_noise_variance():
    rng = np.random.default_rng(2)
    noise = rng.normal(0.0, 1.0, size=2000)
    noisy = 5.0 + noise
    filtered = ema_filter(noisy, 0.05)
    # skip warm-up transient
    assert math.isfinite(np.std(filtered))
    assert np.std(filtered[500:]) < np.std(noisy[500:])
