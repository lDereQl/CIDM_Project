import numpy as np
import pytest

from gaze.calibration import GazeMapper

RNG = np.random.default_rng(0)
W_TRUE = np.array([[12.0, -3.0], [-2.0, 25.0], [300.0, 10.0], [5.0, 400.0], [320.0, 240.0]])


def make_data(n, noise=0.0):
    features = RNG.uniform([-20, -15, 0.3, 0.3], [20, 15, 0.7, 0.7], size=(n, 4))
    design = np.hstack([features, np.ones((n, 1))])
    points = design @ W_TRUE + RNG.normal(0, noise, size=(n, 2))
    return features, points


def test_fit_recovers_known_linear_map():
    features, points = make_data(30)
    mapper = GazeMapper.fit(features, points)
    test_features, test_points = make_data(10)
    for f, p in zip(test_features, test_points):
        x, y = mapper.predict(f)
        assert x == pytest.approx(p[0], abs=1e-3)
        assert y == pytest.approx(p[1], abs=1e-3)


def test_fit_with_noise_stays_close():
    features, points = make_data(60, noise=2.0)
    mapper = GazeMapper.fit(features, points)
    test_features, test_points = make_data(20)
    errors = [np.hypot(*(np.array(mapper.predict(f)) - p)) for f, p in zip(test_features, test_points)]
    assert np.mean(errors) < 5.0


def test_fit_rejects_too_few_samples():
    features, points = make_data(5)
    with pytest.raises(ValueError):
        GazeMapper.fit(features, points)


def test_fit_rejects_degenerate_samples():
    features = np.tile([1.0, 2.0, 0.5, 0.5], (20, 1))
    points = RNG.uniform(0, 600, size=(20, 2))
    with pytest.raises(ValueError):
        GazeMapper.fit(features, points)


def test_save_load_roundtrip(tmp_path):
    features, points = make_data(30)
    mapper = GazeMapper.fit(features, points)
    path = str(tmp_path / "cal.json")
    mapper.save(path)
    loaded = GazeMapper.load(path)
    assert loaded.predict(features[0]) == pytest.approx(mapper.predict(features[0]))


def test_fit_rejects_near_identical_samples():
    features = np.tile([1.0, 2.0, 0.5, 0.5], (20, 1)) + RNG.normal(0, 1e-6, size=(20, 4))
    points = RNG.uniform(0, 600, size=(20, 2))
    with pytest.raises(ValueError):
        GazeMapper.fit(features, points)


def test_count_distinct_points_merges_close_points():
    from gaze.calibration import count_distinct_points

    pts = [(100, 100), (105, 98), (400, 100), (402, 101), (100, 300)]
    assert count_distinct_points(pts, min_dist=30.0) == 3
    assert count_distinct_points([], min_dist=30.0) == 0


def test_leave_one_out_error_is_finite_and_not_below_training_error():
    from gaze.calibration import leave_one_out_error

    features, points = make_data(40, noise=2.0)
    mapper = GazeMapper.fit(features, points)
    train = np.mean([np.hypot(*(np.array(mapper.predict(f)) - p)) for f, p in zip(features, points)])
    loo = leave_one_out_error(features, points)
    assert np.isfinite(loo)
    assert loo >= train * 0.9
    assert loo < 10.0


def test_save_with_meta_roundtrip_and_load_meta(tmp_path):
    features, points = make_data(30)
    mapper = GazeMapper.fit(features, points)
    path = str(tmp_path / "cal.json")
    mapper.save(path, meta={"train_px": 1.5, "leave_one_out_px": 3.0, "samples": 9})
    assert GazeMapper.load_meta(path) == {"train_px": 1.5, "leave_one_out_px": 3.0, "samples": 9}
    assert GazeMapper.load(path).predict(features[0]) == pytest.approx(mapper.predict(features[0]))


def test_load_meta_of_old_file_without_meta_is_empty(tmp_path):
    path = tmp_path / "old.json"
    path.write_text('{"weights": [[0,0],[0,0],[0,0],[0,0],[0,0]]}')
    assert GazeMapper.load_meta(str(path)) == {}
