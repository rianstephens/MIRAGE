"""Preferential Bayesian optimisation from pairwise choices.

Model: Gaussian process preference model with a probit likelihood (Chu and Ghahramani 2005), BoTorch ``PairwiseGP`` with the
Laplace approximation. Acquisition: expected utility of the best option, EUBO (Lin et al. 2022, BoTorch
``AnalyticExpectedUtilityOfBestOption``), which proposes both options of the next pair jointly. The first pairs come from a scrambled
Sobol sequence. Parameters are scaled to the unit cube for the model; the caller sees parameter units.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
from botorch.acquisition.analytic import PosteriorMean
from botorch.acquisition.preference import AnalyticExpectedUtilityOfBestOption
from botorch.fit import fit_gpytorch_mll
from botorch.models.pairwise_gp import PairwiseGP, PairwiseLaplaceMarginalLogLikelihood
from botorch.optim import optimize_acqf

DTYPE = torch.double
# Points closer than this (unit cube, max norm) are the same datapoint of the preference model
DUPLICATE_TOLERANCE = 1e-6


@dataclass
class Parameter:
    name: str
    low: float
    high: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.low) and math.isfinite(self.high) and self.high > self.low):
            raise ValueError(f"parameter {self.name!r}: need finite low < high, got {self.low}, {self.high}")


@dataclass
class Trial:
    index: int
    phase: str  # "sobol" (initial design) or "eubo"
    a: list[float]
    b: list[float]
    seconds: float  # time to propose the pair


@dataclass
class Optimizer:
    """Proposes pairs and learns from choices. Not thread-safe; the server serialises calls per session."""

    parameters: list[Parameter]
    seed: int = 0
    initial_pairs: int = 0  # 0: max(4, dimensions)
    num_restarts: int = 8
    raw_samples: int = 512
    _points: list[torch.Tensor] = field(default_factory=list)  # unit cube
    _comparisons: list[tuple[int, int]] = field(default_factory=list)  # (winner, loser) indices into _points
    _pending: tuple[int, int] | None = None  # indices of the shown pair
    _trials: int = 0
    _model: PairwiseGP | None = None

    def __post_init__(self) -> None:
        if not self.parameters:
            raise ValueError("no parameters")
        self.dimensions = len(self.parameters)
        if self.initial_pairs <= 0:
            self.initial_pairs = max(4, self.dimensions)
        self._low = torch.tensor([p.low for p in self.parameters], dtype=DTYPE)
        self._span = torch.tensor([p.high - p.low for p in self.parameters], dtype=DTYPE)
        self._bounds = torch.stack(
            [torch.zeros(self.dimensions, dtype=DTYPE), torch.ones(self.dimensions, dtype=DTYPE)]
        )
        sobol = torch.quasirandom.SobolEngine(self.dimensions, scramble=True, seed=self.seed)
        self._initial = sobol.draw(2 * self.initial_pairs, dtype=DTYPE)

    @property
    def comparisons(self) -> int:
        return len(self._comparisons)

    def to_parameters(self, unit: torch.Tensor) -> list[float]:
        return (self._low + unit.clamp(0, 1) * self._span).tolist()

    def to_unit(self, values: list[float]) -> torch.Tensor:
        return ((torch.tensor(values, dtype=DTYPE) - self._low) / self._span).clamp(0, 1)

    def next_pair(self) -> Trial:
        """The pair to show next. Call :meth:`record` with the choice before asking again."""
        if self._pending is not None:
            raise RuntimeError("the previous pair has no choice yet")
        started = time.perf_counter()
        index = self._trials
        if index < self.initial_pairs:
            phase, a, b = "sobol", self._initial[2 * index], self._initial[2 * index + 1]
        else:
            phase = "eubo"
            a, b = self._propose(index)
        self._pending = (self._index_of(a), self._index_of(b))
        self._trials += 1
        return Trial(index, phase, self.to_parameters(a), self.to_parameters(b), time.perf_counter() - started)

    def record(self, winner_is_a: bool) -> None:
        if self._pending is None:
            raise RuntimeError("no pair is waiting for a choice")
        a, b = self._pending
        self._comparisons.append((a, b) if winner_is_a else (b, a))
        self._pending = None
        self._model = None

    def model(self) -> PairwiseGP:
        """Preference model fitted to all choices so far"""
        if self._model is None:
            if not self._comparisons:
                raise RuntimeError("no choices yet")
            x = torch.stack(self._points)
            comparisons = torch.tensor(self._comparisons, dtype=torch.long)
            model = PairwiseGP(x, comparisons)
            fit_gpytorch_mll(PairwiseLaplaceMarginalLogLikelihood(model.likelihood, model))
            self._model = model
        return self._model

    def best(self) -> dict:
        """Maximum of the posterior mean utility over the space, and the best shown option by posterior mean"""
        model = self.model()
        torch.manual_seed(self.seed + 7919)
        candidate, _ = optimize_acqf(
            PosteriorMean(model), self._bounds, q=1, num_restarts=self.num_restarts, raw_samples=self.raw_samples
        )
        x = torch.stack(self._points)
        with torch.no_grad():
            posterior = model.posterior(torch.cat([candidate, x]))
            mean = posterior.mean.squeeze(-1)
            std = posterior.variance.clamp_min(0).sqrt().squeeze(-1)
        shown = int(torch.argmax(mean[1:])) if len(x) else 0
        return {
            "model": self.to_parameters(candidate[0]),
            "model_mean": float(mean[0]),
            "model_std": float(std[0]),
            "shown": self.to_parameters(x[shown]),
            "shown_mean": float(mean[1 + shown]),
            "comparisons": self.comparisons,
        }

    def _propose(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        model = self.model()
        torch.manual_seed(self.seed * 100003 + index)
        acquisition = AnalyticExpectedUtilityOfBestOption(pref_model=model)
        pair, _ = optimize_acqf(
            acquisition, self._bounds, q=2, num_restarts=self.num_restarts, raw_samples=self.raw_samples
        )
        a, b = pair[0], pair[1]
        if torch.max(torch.abs(a - b)) <= DUPLICATE_TOLERANCE:
            # A pair of one option carries no information: compare it with the best shown option instead
            with torch.no_grad():
                mean = model.posterior(torch.stack(self._points)).mean.squeeze(-1)
            b = self._points[int(torch.argmax(mean))]
            if torch.max(torch.abs(a - b)) <= DUPLICATE_TOLERANCE:
                b = torch.rand(self.dimensions, dtype=DTYPE)
        return a, b

    def _index_of(self, point: torch.Tensor) -> int:
        point = point.detach().clone().to(DTYPE)
        for i, existing in enumerate(self._points):
            if torch.max(torch.abs(existing - point)) <= DUPLICATE_TOLERANCE:
                return i
        self._points.append(point)
        return len(self._points) - 1
