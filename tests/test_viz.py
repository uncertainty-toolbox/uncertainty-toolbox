"""
Tests for visualizations.
"""

import pytest
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from uncertainty_toolbox.viz import (
    plot_xy,
    plot_intervals,
    plot_intervals_ordered,
    plot_calibration,
    plot_adversarial_group_calibration,
    plot_sharpness,
    plot_residuals_vs_stds,
    filter_subset,
)


@pytest.fixture
def get_test_set():
    y_pred = np.array([1, 2, 3])
    y_std = np.array([0.1, 0.5, 1])
    y_true = np.array([1.5, 3, 2])
    x = np.array([4, 5, 6.5])
    return y_pred, y_std, y_true, x


@pytest.fixture
def get_fig_ax():
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    return fig, ax


def test_plot_xy_returns(get_test_set, get_fig_ax):
    """Test if plot_xy returns correct type."""
    y_pred, y_std, y_true, x = get_test_set
    fig, ax = get_fig_ax
    ax = plot_xy(y_pred, y_std, y_true, x, ax=ax)
    assert isinstance(ax, matplotlib.axes.Axes)


def test_plot_intervals_returns(get_test_set, get_fig_ax):
    """Test if plot_intervals returns correct type."""
    y_pred, y_std, y_true, _ = get_test_set
    fig, ax = get_fig_ax
    ax = plot_intervals(y_pred, y_std, y_true, ax=ax)
    assert isinstance(ax, matplotlib.axes.Axes)


def test_plot_intervals_ordered_returns(get_test_set, get_fig_ax):
    """Test if plot_intervals_ordered returns correct type."""
    y_pred, y_std, y_true, _ = get_test_set
    fig, ax = get_fig_ax
    ax = plot_intervals_ordered(y_pred, y_std, y_true, ax=ax)
    assert isinstance(ax, matplotlib.axes.Axes)


def test_plot_calibration_returns(get_test_set, get_fig_ax):
    """Test if plot_calibration returns correct type."""
    y_pred, y_std, y_true, _ = get_test_set
    fig, ax = get_fig_ax
    ax = plot_calibration(y_pred, y_std, y_true, ax=ax)
    assert isinstance(ax, matplotlib.axes.Axes)


def test_plot_calibration_flip_axes(get_test_set):
    """Test if plot_calibration flips axes and labels when flip_axes=True."""
    y_pred, y_std, y_true, _ = get_test_set
    exp_props = np.array([0.0, 0.5, 1.0])
    obs_props = np.array([0.0, 0.25, 1.0])

    _, ax_default = plt.subplots(1, 1, figsize=(5, 5))
    plot_calibration(
        y_pred, y_std, y_true, exp_props=exp_props, obs_props=obs_props, ax=ax_default
    )
    assert ax_default.get_xlabel() == "Predicted Proportion in Interval"
    assert ax_default.get_ylabel() == "Observed Proportion in Interval"
    np.testing.assert_allclose(ax_default.lines[1].get_xdata(), exp_props)
    np.testing.assert_allclose(ax_default.lines[1].get_ydata(), obs_props)

    _, ax_flipped = plt.subplots(1, 1, figsize=(5, 5))
    plot_calibration(
        y_pred,
        y_std,
        y_true,
        exp_props=exp_props,
        obs_props=obs_props,
        ax=ax_flipped,
        flip_axes=True,
    )
    assert ax_flipped.get_xlabel() == "Observed Proportion in Interval"
    assert ax_flipped.get_ylabel() == "Predicted Proportion in Interval"
    np.testing.assert_allclose(ax_flipped.lines[1].get_xdata(), obs_props)
    np.testing.assert_allclose(ax_flipped.lines[1].get_ydata(), exp_props)
    assert len(ax_flipped.collections) == 1
    assert ax_flipped.texts[0].get_text() == ax_default.texts[0].get_text()

    default_verts = ax_default.collections[0].get_paths()[0].vertices
    flipped_verts = ax_flipped.collections[0].get_paths()[0].vertices
    np.testing.assert_allclose(flipped_verts[:, 0], default_verts[:, 1])
    np.testing.assert_allclose(flipped_verts[:, 1], default_verts[:, 0])

    _, ax_computed = plt.subplots(1, 1, figsize=(5, 5))
    plot_calibration(y_pred, y_std, y_true, ax=ax_computed, flip_axes=True)
    assert ax_computed.get_xlabel() == "Observed Proportion in Interval"
    assert ax_computed.get_ylabel() == "Predicted Proportion in Interval"
    plt.close("all")


def test_plot_adversarial_group_calibration_returns(get_test_set, get_fig_ax):
    """Test if plot_adversarial_group_calibration returns correct type."""
    y_pred, y_std, y_true, _ = get_test_set
    fig, ax = get_fig_ax
    ax = plot_adversarial_group_calibration(y_pred, y_std, y_true, ax=ax)
    assert isinstance(ax, matplotlib.axes.Axes)


def test_plot_sharpness_returns(get_test_set, get_fig_ax):
    """Test if plot_adversarial_group_calibration returns correct type."""
    _, y_std, _, _ = get_test_set
    fig, ax = get_fig_ax
    ax = plot_sharpness(y_std, ax=ax)
    assert isinstance(ax, matplotlib.axes.Axes)


def test_plot_sharpness_nsubset_returns(get_test_set, get_fig_ax):
    """Test if plot_adversarial_group_calibration returns correct type."""
    _, y_std, _, _ = get_test_set
    fig, ax = get_fig_ax
    _test_n_subset = 2
    ax = plot_sharpness(y_std, n_subset=_test_n_subset, ax=ax)
    assert isinstance(ax, matplotlib.axes.Axes)


def test_plot_residuals_vs_stds_returns(get_test_set, get_fig_ax):
    """Test if plot_residuals_vs_stds returns correct type."""
    y_pred, y_std, y_true, _ = get_test_set
    fig, ax = get_fig_ax
    ax = plot_residuals_vs_stds(y_pred, y_std, y_true, ax=ax)
    assert isinstance(ax, matplotlib.axes.Axes)


def test_filter_subset(get_test_set):
    """Test if filter_subset returns correct number of subset elements."""
    y_pred, y_std, y_true, _ = get_test_set
    _test_n_subset = 2
    [y_pred, y_std, y_true] = filter_subset([y_pred, y_std, y_true], _test_n_subset)
    assert len(y_pred) == _test_n_subset
    assert len(y_std) == _test_n_subset
    assert len(y_true) == _test_n_subset
