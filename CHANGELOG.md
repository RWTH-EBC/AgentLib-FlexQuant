# Changelog

## 0.4.1+flexmod.2

Branch `flexmod_setup`. Changes how the indicator writes its results file only; all results are unchanged.

- Add `results_write_mode` to the `FlexibilityIndicator` config. `"rewrite"` (default) keeps the previous behavior: all offers stay in memory, and the whole `results_file` is rewritten after every offer, so writing grows with the square of the simulated time. `"append"` writes only the rows of each new offer and keeps no offers in memory. The file is byte-identical to `"rewrite"`. The first write of a run truncates a file left by an earlier run. An int time step is written as a float: with the default environment offset, the time is an int until the first MPC time step has passed, and `"rewrite"` then shows every time step as a float as well (a run with a single offer at an int time is the only case where the files differ).

## 0.4.1+flexmod.1

Branch `flexmod_setup`, based on 0.4.1. Changes the corrected costs only (`corrected_costs`, `corrected_costs_rel`); costs, energy flexibility and offers are unchanged.

- Fix the indicator receiving the efficiency of the thermal generation unit (`eta_thermal_base`) from whichever MPC sent last: the Baseline MPC now sends it under the alias `_eta_thermal_base`, and the indicator subscribes by alias. The generator raises a `ConfigurationError` if the efficiency is not an output of the Baseline MPC. Without `eta_thermal_base`, the indicator no longer adds an input named `None`.
- Add the optional `stored_electrical_energy_variable` to `correct_costs` (e.g. a battery). Its difference between shadow and Baseline MPC enters the corrected costs without division by `eta_thermal_base`: `corrected_costs = costs - mean(c_el) * (dE_stored / mean(eta) + dE_stored_el)`. The MPCs send it under the aliases `_E_stored_el_base/pos/neg`, and the indicator gets these inputs only if the variable is set. `stored_energy_variable` now denotes the stored thermal energy. Without the new variable, the results are identical to 0.4.1.

## 0.4.1

- Fix FlexibilityIndicator writing no results when using a realtime environment

## 0.4.0

- Fixed cost calculation

## 0.3.1

- Add DOI badge to README
- Implement custom AgentLib plugin loading for custom agents in market and indicator
- Add average thermal efficiency to corrected costs

## 0.3.0

- Zenodo release

## 0.2.0

### New Features
- Added support for distinguishing feed-in and consumption electricity tariffs in the flexibility indicator (new `price_variable_feed_in` config/input in `FlexibilityIndicator`, `feed_in_price_series` field in `FlexibilityKPIs` and `FlexibilityData`)
- Added multiprocessing support for loading simulation results, improving performance on large result sets
- Added support for custom objectives in shadow MPCs
- Added baseline power prediction as an input to shadow MPCs
- Included CasADi-based simulator as an optimization backend option
- Added support for using a control variable as the flexibility boundary
- Added CI test for the `OneRoom_CIA` example
- Added coverage report and badge
- Added repository logo

### Changes
- Improved MPC callback structure: the Baseline MPC now sends its full knowledge (states, inputs, and controls) to shadow MPCs, ensuring they operate on consistent information; shadows wait for all variables before executing their step
- Adjusted handling of custom inputs in MPC modules
- Adapted results path function and example scripts
- Updated package requirements and dependencies

### Bug Fixes
- Fixed simulation results file path resolution
- Fixed alias handling in MPC modules
- Fixed CIA (Combined Integer Approach) backend
- Fixed cost calculation in flexibility KPIs
- Fixed path input handling
- Fixed `agentlib_mpc` import
- Removed erroneous error raise in flexibility indicator
- Improved pylint score and code quality

## 0.1.0

- Added first version of code
- Added CHANGELOG
- Added CI integration
