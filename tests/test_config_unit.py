from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from pteval import evaluate_models, tools_cfg

CFG_KEYS = (
    "fancy_print",
    "precision",
    "auto_unit",
    "ignore_oom",
    "auto_unpacking",
    "handle_args",
)


def test_tools_cfg_reset_and_override_restore_all_defaults():
    tools_cfg.reset()
    original = {key: getattr(tools_cfg, key) for key in CFG_KEYS}
    try:
        with tools_cfg.override(precision=6, fancy_print=False, auto_unit=False):
            assert tools_cfg.precision == 6
            assert tools_cfg.fancy_print is False
            assert tools_cfg.auto_unit is False
            tools_cfg.precision = 8
        assert tools_cfg.precision == original["precision"]
        assert tools_cfg.fancy_print is original["fancy_print"]
        assert tools_cfg.auto_unit is original["auto_unit"]

        with pytest.raises(TypeError, match="Unknown tools_cfg"):
            with tools_cfg.override(not_a_setting=True):
                pass

        tools_cfg.precision = 9
        tools_cfg.fancy_print = False
        tools_cfg.auto_unit = False
        tools_cfg.ignore_oom = False
        tools_cfg.auto_unpacking = False
        tools_cfg.handle_args = False
        tools_cfg.reset()
        assert tools_cfg.precision == 3
        assert tools_cfg.fancy_print is True
        assert tools_cfg.auto_unit is True
        assert tools_cfg.ignore_oom is True
        assert tools_cfg.auto_unpacking is True
        assert tools_cfg.handle_args is True
    finally:
        tools_cfg.reset()


def test_evaluate_models_does_not_mutate_global_tools_cfg():
    tools_cfg.reset()
    try:
        tools_cfg.precision = 5
        tools_cfg.fancy_print = False
        tools_cfg.auto_unit = False
        tools_cfg.ignore_oom = False
        tools_cfg.auto_unpacking = False
        tools_cfg.handle_args = True
        before = {key: getattr(tools_cfg, key) for key in CFG_KEYS}

        model = nn.Linear(4, 2)
        with patch(
            "pteval.integrated_evaluation.get_count_par",
            return_value={"model_1": 10},
        ) as par_mock:
            result = evaluate_models(
                model,
                inputs=torch.randn(1, 4),
                metrics=["num_par"],
                devices="cpu",
                inputs_auto_unpacking=False,
            )

        assert result == {"num_par": {"model_1": 10}}
        assert par_mock.call_args.kwargs["handle_args"] is False
        assert par_mock.call_args.kwargs["auto_unpacking"] is False
        after = {key: getattr(tools_cfg, key) for key in CFG_KEYS}
        assert after == before
    finally:
        tools_cfg.reset()
