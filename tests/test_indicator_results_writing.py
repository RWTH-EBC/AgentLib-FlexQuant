"""Tests of the results file of the indicator: "append" gives the same file as "rewrite".

A stub of the indicator module (no agent) gets synthetic inputs for a sequence of offers
and writes its results with the real write_results and save_offer_results. The files of
both write modes are compared byte for byte after every offer.
"""
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pydantic
import pytest

root_path = Path(__file__).parent.parent
sys.path.insert(0, str(root_path))

import agentlib_flexquant.data_structures.globals as glbs  # noqa: E402
from agentlib_flexquant.data_structures.flex_kpis import FlexibilityKPIs  # noqa: E402
from agentlib_flexquant.modules.flexibility_indicator import (  # noqa: E402
    FlexibilityIndicatorModule,
    FlexibilityIndicatorModuleConfig,
)
from agentlib_flexquant.utils.config_management import (  # noqa: E402
    to_dict_and_remove_unnecessary_fields,
)

TIME_STEP = 900
HORIZON = 8
GRID = np.arange(0, (HORIZON + 1) * TIME_STEP, TIME_STEP)
COLLOCATION = sorted(k * TIME_STEP + tau for k in range(HORIZON) for tau in (190.19, 709.81))
MPC_INDEX = sorted(set(GRID.astype(float)) | set(COLLOCATION))
# offer timestamps; the repeated 1800.0 is not newer and must be skipped. The first is
# an int, as the environment time is with the default offset until the first MPC step.
TIMESTAMPS = [0, 900.0, 1800.0, 1800.0, 2700.0, 3600.0, 4500.0, 5400.0]
DIRECTIONS = {"pos": FlexibilityKPIs(direction="positive"),
              "neg": FlexibilityKPIs(direction="negative")}


def _config(tmp_path: Path, mode: str, correction: bool, save_results=True):
    correct_costs = (dict(enable_energy_costs_correction=True, stored_energy_variable="E",
                          eta_thermal_base="COP")
                     if correction else dict(enable_energy_costs_correction=False))
    return FlexibilityIndicatorModuleConfig(
        module_id="indicator", type="agentlib_flexquant.flexibility_indicator",
        _agent_id="indicator", correct_costs=correct_costs,
        results_file=tmp_path / mode / "indicator.csv",
        results_write_mode=mode, save_results=save_results,
    )


class _Indicator(FlexibilityIndicatorModule):
    """The indicator module without an agent: the state of __init__, inputs from dicts."""

    # pylint: disable=super-init-not-called
    def __init__(self, config: FlexibilityIndicatorModuleConfig):
        self._config = config
        self.logger = logging.getLogger("test_indicator")
        names = [v.name for v in config.inputs + config.outputs + config.parameters]
        names += [config.price_variable, config.price_variable_feed_in]
        self.var_list = [name for name in names if name != glbs.FLEXIBILITY_OFFER]
        self.time = []
        self._input_timestamp = None
        self.df = pd.DataFrame(columns=pd.Series(self.var_list))
        self._results_file_started = False
        self.data = SimpleNamespace()
        self.values = {}

    def get(self, name: str):
        return SimpleNamespace(value=self.values[name])

    def set_inputs(self, timestamp: float, data: SimpleNamespace, values: dict):
        self._input_timestamp = timestamp
        self.data = data
        self.values = values


def _offer(rng: np.random.Generator, correction: bool):
    """Inputs of one offer as the indicator receives them: float series of the MPCs,
    scalar KPIs, parameters, and bools (or None without the end deviation check)."""

    def series(index, nan_share=0.1):
        values = rng.normal(size=len(index)) * 10.0 ** rng.integers(-6, 4)
        values[rng.random(len(index)) < nan_share] = np.nan
        return pd.Series(values, index=list(index))

    data = SimpleNamespace(
        power_profile_base=series(MPC_INDEX),
        power_profile_flex_pos=series(MPC_INDEX),
        power_profile_flex_neg=series(MPC_INDEX),
        electricity_price_series=pd.Series(rng.choice([30.0, 37.0, 41.5], len(GRID)),
                                           index=GRID),
        feed_in_price_series=pd.Series(7.7, index=GRID),
    )
    for suffix in ("base", "flex_pos", "flex_neg"):
        setattr(data, f"stored_energy_profile_{suffix}",
                series(GRID, 0) if correction else None)
        setattr(data, f"stored_el_energy_profile_{suffix}", None)
    data.eta_thermal_base = series(COLLOCATION, 0) if correction else None

    flex_window = GRID[(GRID >= 1800) & (GRID <= 3600)]
    values = {
        glbs.PREP_TIME: 900, glbs.MARKET_TIME: 900, glbs.FLEX_EVENT_DURATION: 1800,
        glbs.TIME_STEP: TIME_STEP, glbs.PREDICTION_HORIZON: HORIZON,
        glbs.COLLOCATION_TIME_GRID: COLLOCATION,
    }
    for kpis in DIRECTIONS.values():
        for kpi in (kpis.power_flex_full, kpis.power_flex_offer):
            values[kpi.get_kpi_identifier()] = series(flex_window, 0)
        for kpi in (kpis.power_flex_offer_min, kpis.power_flex_offer_max,
                    kpis.power_flex_offer_avg, kpis.energy_flex, kpis.costs,
                    kpis.corrected_costs, kpis.costs_rel, kpis.corrected_costs_rel):
            values[kpi.get_kpi_identifier()] = float(rng.normal() * 100)
        # set only by the end deviation check, which runs without the cost correction
        values[kpis.power_flex_within_boundary.get_kpi_identifier()] = (
            None if correction else bool(rng.random() < 0.5))
    # the corrected costs stay None without the correction
    if not correction:
        for kpis in DIRECTIONS.values():
            values[kpis.corrected_costs.get_kpi_identifier()] = None
            values[kpis.corrected_costs_rel.get_kpi_identifier()] = None
    return data, values


def _read(path: Path):
    return path.read_bytes() if path.is_file() else None


@pytest.mark.parametrize("correction", [True, False], ids=["float_columns", "object_columns"])
def test_append_equals_rewrite_after_every_offer(tmp_path, correction):
    """Same bytes after every offer; a skipped timestamp appends nothing."""
    rewrite = _Indicator(_config(tmp_path, "rewrite", correction))
    append = _Indicator(_config(tmp_path, "append", correction))
    for path in (rewrite.config.results_file, append.config.results_file):
        path.parent.mkdir()
    rng = np.random.default_rng(1)
    for i, timestamp in enumerate(TIMESTAMPS):
        data, values = _offer(rng, correction)
        for module in (rewrite, append):
            module.set_inputs(timestamp, data, values)
            module.save_offer_results()
        expected = _read(rewrite.config.results_file)
        assert expected is not None
        if i == 0:
            # with only the int time step, rewrite writes "0"; from the second offer
            # on, it writes "0.0" like append
            expected = expected.replace(b"\n0,", b"\n0.0,")
        assert _read(append.config.results_file) == expected
        assert append.df.empty
    # one block per newer timestamp, read back as the indicator's get_results does
    results = append.get_results()
    assert list(results.index.unique(glbs.TIME_STEP)) == sorted(set(TIMESTAMPS))
    assert len(rewrite.df) == len(results)


def test_first_append_truncates_a_stale_file(tmp_path):
    """A file left by an earlier run is replaced at the first write."""
    rewrite = _Indicator(_config(tmp_path, "rewrite", True))
    append = _Indicator(_config(tmp_path, "append", True))
    for path in (rewrite.config.results_file, append.config.results_file):
        path.parent.mkdir()
    append.config.results_file.write_text("stale,content\n1,2\n" * 1000)
    rng = np.random.default_rng(2)
    for timestamp in TIMESTAMPS[1:4]:
        data, values = _offer(rng, True)
        for module in (rewrite, append):
            module.set_inputs(timestamp, data, values)
            module.save_offer_results()
        assert _read(append.config.results_file) == _read(rewrite.config.results_file)


@pytest.mark.parametrize("mode", ["rewrite", "append"])
def test_no_file_without_save_results(tmp_path, mode):
    module = _Indicator(_config(tmp_path, mode, True, save_results=False))
    rng = np.random.default_rng(3)
    for timestamp in TIMESTAMPS[:3]:
        module.set_inputs(timestamp, *_offer(rng, True))
        module.save_offer_results()
    assert not module.config.results_file.exists()
    assert module.df.empty == (mode == "append")


def test_write_mode_config(tmp_path):
    """Default "rewrite" is left out of the generated config, "append" is kept."""
    default = FlexibilityIndicatorModuleConfig(
        module_id="indicator", type="agentlib_flexquant.flexibility_indicator",
        _agent_id="indicator")
    assert default.results_write_mode == "rewrite"
    assert "results_write_mode" not in to_dict_and_remove_unnecessary_fields(default)
    append = _config(tmp_path, "append", True)
    assert to_dict_and_remove_unnecessary_fields(append)["results_write_mode"] == "append"
    with pytest.raises(pydantic.ValidationError):
        _config(tmp_path, "overwrite", True)
