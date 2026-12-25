# Copyright (c) 2023 lightning-uq-box. All rights reserved.
# Licensed under the Apache License 2.0.

"""Regression tests for issue 150: burnin_epochs storage and use."""

from torch import nn

from lightning_uq_box.uq_methods import MVERegression, MVEPxRegression


def _regression_model() -> MVERegression:
    return MVERegression(nn.Linear(1, 2), burnin_epochs=2)


def test_mve_regression_stores_burnin_epochs() -> None:
    assert _regression_model().burnin_epochs == 2


def test_mve_px_regression_defaults_to_no_burnin() -> None:
    model = MVEPxRegression(nn.Conv2d(1, 2, kernel_size=1))
    assert model.burnin_epochs == 0


def test_mve_px_regression_accepts_burnin_epochs() -> None:
    model = MVEPxRegression(nn.Conv2d(1, 2, kernel_size=1), burnin_epochs=3)
    assert model.burnin_epochs == 3
