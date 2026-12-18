"""Simulated participant: a known utility with probit choice noise, to check the optimiser and the service before a real session.

Utility: u(x) = -sum(((x - target) / span)^2) over the parameters. P(choose a) = Phi((u(a) - u(b)) / noise). The run reports the
normalised distance (RMS over parameters, in units of each range) between the target and the posterior-mean optimum, and the same
distance for the best of the shown options, after the last trial.
"""

from __future__ import annotations

import json
import math
import random
import urllib.request
from dataclasses import dataclass

from .optimizer import Optimizer, Parameter
from .space import opacity12

# Target of the simulated participant for opacity12: head and hands mostly removed, legs kept, sharp gradients on the hands
TARGET = {
    "head": 0.9,
    "torso": 0.2,
    "arms": 0.0,
    "hands": 0.7,
    "legs": 0.1,
    "feet": 0.5,
    "head_fade": 0.3,
    "torso_fade": 0.8,
    "arms_fade": 0.5,
    "hands_fade": 0.2,
    "legs_fade": 0.6,
    "feet_fade": 0.4,
}


@dataclass
class Participant:
    parameters: list[Parameter]
    target: list[float]
    noise: float
    rng: random.Random

    def utility(self, x: list[float]) -> float:
        return -sum(((v - t) / (p.high - p.low)) ** 2 for v, t, p in zip(x, self.target, self.parameters, strict=True))

    def prefers_first(self, first: list[float], second: list[float]) -> bool:
        difference = self.utility(first) - self.utility(second)
        if self.noise <= 0:
            return difference >= 0
        probability = 0.5 * (1.0 + math.erf(difference / (self.noise * math.sqrt(2.0))))
        return self.rng.random() < probability

    def random_distance(self) -> float:
        """Expected RMS distance of a uniform random point: E[(U - t)^2] = 1/12 + (t - 1/2)^2 per parameter in unit range"""
        units = [(t - p.low) / (p.high - p.low) for t, p in zip(self.target, self.parameters, strict=True)]
        return math.sqrt(sum(1.0 / 12.0 + (u - 0.5) ** 2 for u in units) / len(units))

    def distance(self, x: list[float]) -> float:
        terms = [((v - t) / (p.high - p.low)) ** 2 for v, t, p in zip(x, self.target, self.parameters, strict=True)]
        return math.sqrt(sum(terms) / len(terms))


def run_local(
    trials: int,
    seed: int,
    noise: float,
    parameters: list[Parameter] | None = None,
    target: list[float] | None = None,
    **optimizer_options,
) -> dict:
    parameters = parameters or opacity12()
    target = target or [TARGET[p.name] for p in parameters]
    participant = Participant(parameters, target, noise, random.Random(seed))
    optimizer = Optimizer(parameters, seed=seed, **optimizer_options)
    for _ in range(trials):
        trial = optimizer.next_pair()
        optimizer.record(participant.prefers_first(trial.a, trial.b))
    best = optimizer.best()
    return {
        "trials": trials,
        "model_distance": participant.distance(best["model"]),
        "shown_distance": participant.distance(best["shown"]),
        "random_distance": participant.random_distance(),
        "best": best,
    }


def _post(url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload or {}).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def run_http(url: str, trials: int, seed: int, noise: float) -> dict:
    """The protocol the Unity client uses: create a session, then next/choice until done"""
    url = url.rstrip("/")
    created = _post(f"{url}/sessions", {"participant": "simulated", "seed": seed, "trials": trials})
    parameters = [
        Parameter(n, lo, hi) for n, lo, hi in zip(created["names"], created["low"], created["high"], strict=True)
    ]
    participant = Participant(parameters, [TARGET[p.name] for p in parameters], noise, random.Random(seed))
    session = f"{url}/sessions/{created['session']}"
    result = None
    while True:
        pair = _post(f"{session}/next")
        if pair["done"]:
            result = pair["best"]
            break
        choice = "left" if participant.prefers_first(pair["left"], pair["right"]) else "right"
        answer = _post(
            f"{session}/choice",
            {"trial": pair["trial"], "choice": choice, "response_ms": 0.0, "client": {"simulated": True}},
        )
        if answer["done"]:
            result = answer["best"]
            break
    return {
        "trials": trials,
        "model_distance": participant.distance(result["model"]),
        "shown_distance": participant.distance(result["shown"]),
        "random_distance": participant.random_distance(),
        "best": result,
        "log": created["log"],
    }


def main(args) -> None:
    if args.url:
        result = run_http(args.url, args.trials, args.seed, args.noise)
    else:
        result = run_local(args.trials, args.seed, args.noise)
    names = [p.name for p in opacity12()]
    print(f"[pbo] simulated participant, {result['trials']} trials, noise {args.noise}, seed {args.seed}")
    print("[pbo] target:          " + ", ".join(f"{n} {TARGET[n]:+.2f}" for n in names))
    print(
        "[pbo] model optimum:   "
        + ", ".join(f"{n} {v:+.2f}" for n, v in zip(names, result["best"]["model"], strict=True))
    )
    print(
        f"[pbo] RMS distance to the target (share of each range): model optimum {result['model_distance']:.3f}, "
        f"best shown option {result['shown_distance']:.3f}, uniform random point {result['random_distance']:.3f}"
    )
    if "log" in result:
        print(f"[pbo] log: logs/{result['log']}")
