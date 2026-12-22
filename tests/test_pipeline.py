import numpy as np
import pandas as pd

from src.pipeline import (TARGET, calls_to_capture, curve, fit, load, rule_scores,
                          split, COLD)


def test_a_perfect_ranker_captures_everything_from_the_top():
    y = np.array([1] * 100 + [0] * 900)
    score = y.astype(float)
    assert calls_to_capture(y, score, 0.5) <= 0.11
    assert calls_to_capture(y, score, 1.0) <= 0.11


def test_a_reversed_ranker_needs_almost_every_call():
    y = np.array([1] * 100 + [0] * 900)
    score = 1.0 - y.astype(float)
    assert calls_to_capture(y, score, 0.5) > 0.9


def test_a_random_ranker_needs_about_half_the_calls():
    rng = np.random.default_rng(1)
    y = (rng.random(20000) < 0.1).astype(int)
    assert 0.35 < calls_to_capture(y, rng.random(20000), 0.5) < 0.65


def test_the_curve_only_grows_and_ends_at_everything():
    rng = np.random.default_rng(2)
    y = (rng.random(5000) < 0.2).astype(int)
    rows = curve(y, rng.random(5000))
    assert rows[-1]["calls"] == 5000
    assert rows[-1]["captured"] == 1.0
    captured = [row["captured"] for row in rows]
    assert captured == sorted(captured)


def test_split_keeps_time_order():
    frame = pd.DataFrame({TARGET: [0] * 100, "x": range(100)})
    train, test = split(frame, 0.8)
    assert train["x"].max() < test["x"].min()


def test_the_rule_scores_are_probabilities():
    frame = load()
    train, test = split(frame)
    scores = rule_scores(train, test)
    assert scores.min() >= 0.0 and scores.max() <= 1.0


def test_the_model_does_not_use_the_call_duration():
    frame = load().head(3000)
    honest = [c for c in frame.columns if c not in (TARGET, "duration")]
    assert "duration" not in honest
    pipe = fit(frame, honest, "logistic")
    used = [column for _, _, columns in pipe.named_steps["prep"].transformers_ for column in columns]
    assert "duration" not in used
    assert "euribor3m" in used


def test_cold_clients_are_the_ones_never_contacted():
    frame = load()
    _, test = split(frame)
    cold = test[test[COLD] == "nonexistent"]
    assert len(cold) > 1000
    assert (cold["previous"] == 0).all()
