# MIRAGE preference BO

Preferential Bayesian optimisation of the person DR from pairwise choices, for the preference study in the MIRAGE VR scene (main README, "Preference BO"). The Unity client is `MIRAGE Unity/Assets/Resources/Scripts/Preference/`.

## Method

- Space `opacity12` (`mirage_pbo/space.py`): for each of six body regions (head, torso, arms, hands, legs, feet) an opacity DR from 0 (no DR) to 1 (removed) and a gradient fade (`<region>_fade`) from 0.1 to 1. Parameters are scaled to the unit cube for the model.
- Model: Gaussian process preference model with a probit likelihood (Chu and Ghahramani, 2005), BoTorch `PairwiseGP` fitted with `PairwiseLaplaceMarginalLogLikelihood`. Points closer than 1e-6 in the unit cube are one datapoint.
- Initial design: max(4, dimensions) pairs from a scrambled Sobol sequence (seeded).
- Acquisition: expected utility of the best option, EUBO (Lin et al., 2022, `AnalyticExpectedUtilityOfBestOption`), optimised jointly over both options of the pair. If both options coincide, the second becomes the best shown option.
- Estimate: the maximum of the posterior mean utility, and the shown option with the highest posterior mean.
- Side: which option is shown on the left is drawn per trial from the session seed.

## Run

```powershell
cd PreferenceBO
uv run mirage-pbo serve
```

`uv` creates `.venv` with Python 3.12, PyTorch (CPU) and BoTorch from `uv.lock` on the first run. The service listens on `http://127.0.0.1:8765`. For a standalone headset build, pass `--host` with the PC's LAN address and set `PreferenceStudy.ServiceUrl` to match.

Check the optimiser with a simulated participant (target and noise in `mirage_pbo/simulate.py`), in process or against a running service:

```powershell
uv run mirage-pbo simulate --trials 100 --seed 1
uv run mirage-pbo simulate --trials 100 --seed 1 --url http://127.0.0.1:8765
uv run pytest
```

## API

| Request | Body | Reply |
|---|---|---|
| `POST /sessions` | `participant` (code: letters, digits, `_`, `-`), `seed`, `trials`, `initial` (0 = default), `space` | `session`, `names`, `low`, `high`, `trials`, `initial`, `log` |
| `POST /sessions/<id>/next` | none | `trial`, `phase` (`sobol` or `eubo`), `left`, `right` (values in the order of `names`), `done`; the same pair until it is answered; after the last trial `done` and `best` |
| `POST /sessions/<id>/choice` | `trial`, `choice` (`left` or `right`), `response_ms`, `client` (object) | `comparisons`, `done`, and `best` after the last trial |
| `GET /sessions/<id>/best` | none | `model`, `model_mean`, `model_std`, `shown`, `shown_mean`, `comparisons` |
| `GET /health` | none | `ok`, package versions |

## Logs

One JSON line per event in `logs/<UTC time>_<participant>_seed<seed>.jsonl` (ignored by git):

- `session`: participant code, seed, trials, space, parameter names and bounds, package versions.
- `pair`: trial, phase, options `a` and `b`, `left_is_a`, time to propose the pair.
- `choice`: trial, `left` or `right`, winner (`a` or `b`) with its values and the loser's, response time from the persons' onset (ms), and the client's state: stereo, minimum viewing time, persons matched to each side and to neither, the copies' image positions, input device.
- `best`: the estimate after the last trial.

The logs contain no names, only the participant code. Publish them with the analysis scripts after checking that the codes cannot identify participants.
