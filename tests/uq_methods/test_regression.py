# Copyright (c) 2023 lightning-uq-box. All rights reserved.
# Licensed under the Apache License 2.0.

"""Test Regression Tasks."""

import os
from pathlib import Path
from typing import Any
from unittest.mock import PropertyMock, patch

import pytest
import torch
from conftest import minimal_cli_overrides, minimal_trainer_kwargs
from lightning import Trainer
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from pytest import TempPathFactory
from torch import Tensor, nn

from lightning_uq_box.datamodules import ToyHeteroscedasticDatamodule
from lightning_uq_box.main import get_uq_box_cli
from lightning_uq_box.uq_methods import (
    NLL,
    DeepEnsembleRegression,
    MVEBase,
    MVERegression,
)

model_config_paths = [
    "tests/configs/regression/zigzag.yaml",
    "tests/configs/regression/masked_ensemble_mse.yaml",
    "tests/configs/regression/masked_ensemble_nll.yaml",
    "tests/configs/regression/mc_dropout_mse.yaml",
    "tests/configs/regression/mc_dropout_nll.yaml",
    "tests/configs/regression/mean_variance_estimation.yaml",
    "tests/configs/regression/qr_model.yaml",
    "tests/configs/regression/der.yaml",
    "tests/configs/regression/bnn_vi_elbo.yaml",
    "tests/configs/regression/bnn_vi.yaml",
    "tests/configs/regression/bnn_vi_batched.yaml",
    "tests/configs/regression/bnn_vi_lv_first_batched.yaml",
    "tests/configs/regression/bnn_vi_lv_first.yaml",
    "tests/configs/regression/bnn_vi_lv_last.yaml",
    "tests/configs/regression/swag.yaml",
    "tests/configs/regression/sgld_mse.yaml",
    "tests/configs/regression/sgld_nll.yaml",
    "tests/configs/regression/dkl.yaml",
    "tests/configs/regression/due.yaml",
    "tests/configs/regression/cards.yaml",
    "tests/configs/regression/sngp.yaml",
    "tests/configs/regression/vbll.yaml",
    "tests/configs/regression/mixture_density.yaml",
    "tests/configs/regression/density_layer.yaml",
    "tests/configs/regression/epinet.yaml",
]

data_config_paths = ["tests/configs/regression/toy_regression.yaml"]


class TestRegressionTask:
    @pytest.mark.parametrize("model_config_path", model_config_paths)
    @pytest.mark.parametrize("data_config_path", data_config_paths)
    def test_trainer(
        self,
        model_config_path: str,
        data_config_path: str,
        tmp_path: Path,
        accelerator_config: dict,
    ) -> None:
        args = [
            "--config",
            model_config_path,
            "--config",
            data_config_path,
        ] + minimal_cli_overrides(
            accelerator_config,
            tmp_path,
            max_epochs=2
            if any(
                name in model_config_path
                for name in (
                    "bnn_vi_elbo",
                    "mc_dropout",
                    "mean_variance",
                    "sgld",
                    "swag",
                )
            )
            else 1,
            checkpoints=True,
        )

        cli = get_uq_box_cli(args)
        cli.trainer.fit(cli.model, cli.datamodule)
        cli.trainer.test(ckpt_path="best", datamodule=cli.datamodule)

        # assert predictions are saved
        assert os.path.exists(
            os.path.join(cli.trainer.default_root_dir, cli.model.pred_file_name)
        )


posthoc_config_paths = [
    "tests/configs/regression/conformal_qr.yaml",
    "tests/configs/regression/conformal_qr_with_module.yaml",
]


class TestPosthoc:
    @pytest.mark.parametrize("model_config_path", posthoc_config_paths)
    @pytest.mark.parametrize("data_config_path", data_config_paths)
    def test_trainer(
        self,
        model_config_path: str,
        data_config_path: str,
        tmp_path: Path,
        accelerator_config: dict,
    ) -> None:
        args = [
            "--config",
            model_config_path,
            "--config",
            data_config_path,
        ] + minimal_cli_overrides(accelerator_config, tmp_path, checkpoints=True)

        cli = get_uq_box_cli(args)
        cli.trainer.fit(cli.model, train_dataloaders=cli.datamodule.calib_dataloader())
        cli.trainer.test(ckpt_path="best", datamodule=cli.datamodule)


ensemble_model_config_paths = [
    "tests/configs/regression/mc_dropout_mse.yaml",
    "tests/configs/regression/mc_dropout_nll.yaml",
    "tests/configs/regression/mean_variance_estimation.yaml",
]


class TestDeepEnsemble:
    @pytest.fixture(
        params=[
            (model_config_path, data_config_path)
            for model_config_path in ensemble_model_config_paths
            for data_config_path in data_config_paths
        ]
    )
    def ensemble_members_dict(
        self, request, tmp_path_factory: TempPathFactory, accelerator_config: dict
    ) -> list[dict[str, Any]]:
        model_config_path, data_config_path = request.param
        # train networks for deep ensembles
        ckpt_paths = []
        for i in range(2):
            tmp_path = tmp_path_factory.mktemp(f"run_{i}")

            args = [
                "--config",
                model_config_path,
                "--config",
                data_config_path,
            ] + minimal_cli_overrides(
                accelerator_config,
                tmp_path,
                max_epochs=2
                if "mc_dropout" in model_config_path
                or "mean_variance" in model_config_path
                else 1,
                checkpoints=True,
            )

            cli = get_uq_box_cli(args)
            cli.trainer.fit(cli.model, cli.datamodule)

            ckpt_cb = cli.trainer.checkpoint_callback
            assert isinstance(ckpt_cb, ModelCheckpoint)
            ckpt_file = ckpt_cb.best_model_path
            assert ckpt_file
            ckpt_paths.append({"base_model": cli.model, "ckpt_path": ckpt_file})

        return ckpt_paths

    def test_deep_ensemble(
        self,
        ensemble_members_dict: list[dict[str, Any]],
        tmp_path: Path,
        accelerator_config: dict,
    ) -> None:
        """Test Deep Ensemble."""
        ensemble_model = DeepEnsembleRegression(ensemble_members_dict)

        datamodule = ToyHeteroscedasticDatamodule(n_points=20, batch_size=4)

        trainer = Trainer(**minimal_trainer_kwargs(accelerator_config, tmp_path))

        trainer.test(ensemble_model, datamodule=datamodule)

        assert os.path.exists(
            os.path.join(trainer.default_root_dir, ensemble_model.pred_file_name)
        )

    def test_mve_gmm_single_model(
        self, tmp_path: Path, accelerator_config: dict
    ) -> None:
        """Test whether DeepEnsembleRegression reduces to a single MVE model for
        one ensemble member.
        """
        seed_everything(123)
        mve_path = "tests/configs/regression/mean_variance_estimation.yaml"
        data_config_path = data_config_paths[0]

        args = [
            "--config",
            mve_path,
            "--config",
            data_config_path,
        ] + minimal_cli_overrides(
            accelerator_config, tmp_path, max_epochs=2, checkpoints=True
        )

        cli = get_uq_box_cli(args)
        cli.trainer.fit(cli.model, cli.datamodule)

        ckpt_cb = cli.trainer.checkpoint_callback
        assert isinstance(ckpt_cb, ModelCheckpoint)
        ckpt_file = ckpt_cb.best_model_path
        assert ckpt_file
        mve_model = cli.model
        trained_model = [{"base_model": mve_model, "ckpt_path": ckpt_file}]

        pred_model_mve_gmm = DeepEnsembleRegression(ensemble_members=trained_model)

        pred_mve = mve_model.predict_step(cli.datamodule.X_test)
        pred_mve_gmm = pred_model_mve_gmm.predict_step(cli.datamodule.X_test)

        # pred_uct, aleatoric_uct, pred
        for key in set(pred_mve.keys()) & set(pred_mve_gmm.keys()):
            aa = pred_mve[key].squeeze()
            bb = pred_mve_gmm[key].squeeze()
            # NOTE: max(abs(aa-bb)) ~ 1.2e-07, that's quite high, even for float32.
            # Either one of the hard-cocded eps values, or too much of
            # sqrt(exp(log(...))**2).
            assert torch.allclose(aa, bb, rtol=0, atol=1e-6), (
                f"{torch.max(torch.abs(aa-bb))=}"
            )


frozen_config_paths = [
    "tests/configs/regression/mc_dropout_nll.yaml",
    "tests/configs/regression/bnn_vi_elbo.yaml",
    "tests/configs/regression/dkl.yaml",
    "tests/configs/regression/due.yaml",
    "tests/configs/regression/sngp.yaml",
    "tests/configs/regression/qr_model.yaml",
]


class TestFrozenBackbone:
    @pytest.mark.parametrize("model_config_path", frozen_config_paths)
    def test_freeze_backbone(self, model_config_path: str) -> None:
        cli = get_uq_box_cli(
            ["--config", model_config_path, "--model.freeze_backbone", "True"]
        )
        model = cli.model
        try:
            assert not all(
                param.requires_grad for param in model.model.model[0].parameters()
            )
            assert all(
                param.requires_grad for param in model.model.model[-1].parameters()
            )
        except AttributeError:
            # check that entire feature extractor is frozen
            assert not all(
                param.requires_grad for param in model.feature_extractor.parameters()
            )


class TestMVEBurnin:
    def test_mve_base_uses_burnin_epochs_without_save_hyperparameters(self) -> None:
        class MinimalMVE(MVEBase):
            def adapt_output_for_metrics(self, out: Tensor) -> Tensor:
                return out[:, 0:1]

        seed_everything(0)
        mve = MinimalMVE(model=nn.Linear(2, 2), burnin_epochs=2)
        assert mve.burnin_epochs == 2
        assert "burnin_epochs" not in mve.hparams

        batch = {"input": torch.randn(4, 2), "target": torch.randn(4, 1)}
        with torch.no_grad():
            out = mve.forward(batch["input"])
            expected_mse = nn.functional.mse_loss(
                mve.adapt_output_for_metrics(out), batch["target"]
            )
            expected_nll = NLL()(out, batch["target"])
        assert not torch.allclose(expected_mse, expected_nll)

        for epoch, expected in [
            (0, expected_mse),
            (1, expected_mse),
            (2, expected_nll),
        ]:
            with patch.object(
                MinimalMVE,
                "current_epoch",
                new_callable=PropertyMock,
                return_value=epoch,
            ):
                loss = mve.training_step(batch, 0)
            assert torch.allclose(loss, expected)

    def test_mve_regression_switches_from_mse_to_nll(self) -> None:
        seed_everything(0)
        mve = MVERegression(model=nn.Linear(2, 2), burnin_epochs=2)
        assert mve.burnin_epochs == 2

        batch = {"input": torch.randn(4, 2), "target": torch.randn(4, 1)}
        with torch.no_grad():
            out = mve.forward(batch["input"])
            expected_mse = nn.functional.mse_loss(
                mve.adapt_output_for_metrics(out), batch["target"]
            )
            expected_nll = NLL()(out, batch["target"])
        assert not torch.allclose(expected_mse, expected_nll)

        for epoch, expected in [
            (0, expected_mse),
            (1, expected_mse),
            (2, expected_nll),
        ]:
            with patch.object(
                MVERegression,
                "current_epoch",
                new_callable=PropertyMock,
                return_value=epoch,
            ):
                loss = mve.training_step(batch, 0)
            assert torch.allclose(loss, expected)
