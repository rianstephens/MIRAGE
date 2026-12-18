"""HTTP service for the MIRAGE preference study (localhost JSON, standard library server).

POST /sessions                 {"participant": "P01", "seed": 1, "trials": 40, "space": "opacity12", "initial": 0}
                               -> {"session", "names", "low", "high", "trials", "initial", "log"}
POST /sessions/<id>/next       -> {"trial", "phase", "left": [...], "right": [...], "done": false} (same pair until it is answered)
                               or {"done": true, "best": {...}} after the last trial
POST /sessions/<id>/choice     {"trial": 0, "choice": "left" | "right", "response_ms": 1234.5, "client": {...}}
                               -> {"comparisons", "done"}
GET  /sessions/<id>/best       -> posterior-mean optimum and the best shown option
GET  /health                   -> {"ok": true, "versions": {...}}

Which option is shown on the left is drawn per trial from the session seed and logged. Every event goes to one JSON line in
logs/<time>_<participant>_seed<seed>.jsonl. The next pair is computed in the background while the participant waits between trials.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import botorch
import gpytorch
import torch

from .optimizer import Optimizer, Trial
from .space import DEFAULT_SPACE, space

DEFAULT_PORT = 8765
DEFAULT_LOGS = Path(__file__).resolve().parent.parent / "logs"
VERSIONS = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "botorch": botorch.__version__,
    "gpytorch": gpytorch.__version__,
}


class Session:
    def __init__(self, participant: str, seed: int, trials: int, space_name: str, initial: int, logs: Path) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.participant = participant
        self.seed = seed
        self.trials = trials
        self.space = space_name
        self.parameters = space(space_name)
        self.optimizer = Optimizer(self.parameters, seed=seed, initial_pairs=initial)
        self.sides = random.Random(seed * 7919 + 17)
        self.lock = threading.Lock()
        # One worker: every optimizer call runs on it in submission order
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"pbo-{self.id}")
        self.upcoming: Future[Trial] | None = None
        self.shown: dict | None = None  # the pair waiting for a choice
        logs.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.log_path = logs / f"{stamp}_{participant}_seed{seed}.jsonl"
        self.log(
            "session",
            participant=participant,
            seed=seed,
            trials=trials,
            space=space_name,
            initial=self.optimizer.initial_pairs,
            names=self.names,
            low=[p.low for p in self.parameters],
            high=[p.high for p in self.parameters],
            versions=VERSIONS,
        )
        self.upcoming = self.worker.submit(self.optimizer.next_pair)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.parameters]

    @property
    def done(self) -> bool:
        return self.optimizer.comparisons >= self.trials

    def log(self, event: str, **fields) -> None:
        record = {
            "event": event,
            "time": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "session": self.id,
            **fields,
        }
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    def next(self) -> dict:
        with self.lock:
            if self.shown is not None:
                return self.shown
            if self.done:
                return {"done": True, "best": self.best_locked()}
            trial = (
                self.upcoming.result()
                if self.upcoming is not None
                else self.worker.submit(self.optimizer.next_pair).result()
            )
            self.upcoming = None
            left_is_a = self.sides.random() < 0.5
            left, right = (trial.a, trial.b) if left_is_a else (trial.b, trial.a)
            self.shown = {
                "done": False,
                "trial": trial.index,
                "phase": trial.phase,
                "left": left,
                "right": right,
                "left_is_a": left_is_a,
            }
            self.log(
                "pair",
                trial=trial.index,
                phase=trial.phase,
                a=trial.a,
                b=trial.b,
                left_is_a=left_is_a,
                propose_seconds=round(trial.seconds, 4),
            )
            return self.shown

    def choose(self, trial: int, choice: str, response_ms: float | None, client: dict | None) -> dict:
        if choice not in ("left", "right"):
            raise ValueError("choice must be 'left' or 'right'")
        with self.lock:
            if self.shown is None or self.shown["trial"] != trial:
                raise ValueError(f"trial {trial} is not the pair on show")
            winner_is_a = (choice == "left") == self.shown["left_is_a"]
            self.worker.submit(self.optimizer.record, winner_is_a).result()
            self.log(
                "choice",
                trial=trial,
                choice=choice,
                winner="a" if winner_is_a else "b",
                winner_parameters=self.shown["left"] if choice == "left" else self.shown["right"],
                loser_parameters=self.shown["right"] if choice == "left" else self.shown["left"],
                response_ms=response_ms,
                client=client or {},
            )
            self.shown = None
            if self.done:
                self.upcoming = None
                best = self.best_locked()
                return {"comparisons": self.optimizer.comparisons, "done": True, "best": best}
            self.upcoming = self.worker.submit(self.optimizer.next_pair)
            return {"comparisons": self.optimizer.comparisons, "done": False}

    def best(self) -> dict:
        with self.lock:
            return self.best_locked()

    def best_locked(self) -> dict:
        if self.optimizer.comparisons == 0:
            return {"comparisons": 0}
        best = self.worker.submit(self.optimizer.best).result()
        self.log("best", **best)
        return best


class Service:
    def __init__(self, logs: Path) -> None:
        self.logs = logs
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()

    def create(self, body: dict) -> dict:
        participant = str(body.get("participant", "anonymous"))
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", participant):
            raise ValueError("participant: 1-40 letters, digits, '_' or '-' (a code, not a name)")
        seed = int(body.get("seed", 0))
        trials = int(body.get("trials", 40))
        if not 1 <= trials <= 500:
            raise ValueError("trials: 1-500")
        session = Session(
            participant, seed, trials, str(body.get("space", DEFAULT_SPACE)), int(body.get("initial", 0)), self.logs
        )
        with self.lock:
            self.sessions[session.id] = session
        return {
            "session": session.id,
            "names": session.names,
            "low": [p.low for p in session.parameters],
            "high": [p.high for p in session.parameters],
            "trials": trials,
            "initial": session.optimizer.initial_pairs,
            "log": session.log_path.name,
        }

    def get(self, session_id: str) -> Session:
        with self.lock:
            session = self.sessions.get(session_id)
        if session is None:
            raise KeyError(f"no session {session_id}")
        return session


def make_handler(service: Service) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            sys.stderr.write(f"[pbo] {self.address_string()} {format % args}\n")

        def reply(self, status: int, payload: dict) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def body(self) -> dict:
            if not self.raw:
                return {}
            value = json.loads(self.raw.decode("utf-8"))
            if not isinstance(value, dict):
                raise TypeError("the body must be a JSON object")
            return value

        def route(self, method: str) -> None:
            # Read every body first: an unread body stays in a kept-alive connection and corrupts the next request
            self.raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            parts = [part for part in self.path.split("?")[0].split("/") if part]
            try:
                if method == "GET" and parts == ["health"]:
                    self.reply(200, {"ok": True, "versions": VERSIONS, "sessions": len(service.sessions)})
                elif method == "POST" and parts == ["sessions"]:
                    self.reply(200, service.create(self.body()))
                elif len(parts) == 3 and parts[0] == "sessions":
                    session = service.get(parts[1])
                    if method == "POST" and parts[2] == "next":
                        self.reply(200, session.next())
                    elif method == "POST" and parts[2] == "choice":
                        body = self.body()
                        response_ms = body.get("response_ms")
                        self.reply(
                            200,
                            session.choose(
                                int(body["trial"]),
                                str(body["choice"]),
                                float(response_ms) if response_ms is not None else None,
                                body.get("client") if isinstance(body.get("client"), dict) else None,
                            ),
                        )
                    elif method == "GET" and parts[2] == "best":
                        self.reply(200, session.best())
                    else:
                        self.reply(404, {"error": f"no route {method} {self.path}"})
                else:
                    self.reply(404, {"error": f"no route {method} {self.path}"})
            except KeyError as error:
                self.reply(404, {"error": str(error).strip("'")})
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                self.reply(400, {"error": str(error)})
            except Exception as error:  # noqa: BLE001 (reported to the client and logged; the server keeps running)
                self.log_message("error: %r", error)
                self.reply(500, {"error": repr(error)})

        def do_GET(self) -> None:
            self.route("GET")

        def do_POST(self) -> None:
            self.route("POST")

    return Handler


def serve(host: str, port: int, logs: Path) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(Service(logs)))
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mirage-pbo", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command")
    run = sub.add_parser("serve", help="run the service (default)")
    run.add_argument(
        "--host",
        default="127.0.0.1",
        help="127.0.0.1 for Quest Link / the Editor; the PC's LAN address for a standalone build",
    )
    run.add_argument("--port", type=int, default=DEFAULT_PORT)
    run.add_argument("--logs", type=Path, default=DEFAULT_LOGS)
    simulate = sub.add_parser("simulate", help="a simulated participant against the optimizer or a running service")
    simulate.add_argument("--trials", type=int, default=40)
    simulate.add_argument("--seed", type=int, default=1)
    simulate.add_argument(
        "--noise", type=float, default=0.1, help="probit noise of the simulated choices (utility units)"
    )
    simulate.add_argument("--url", default=None, help="drive a running service over HTTP, e.g. http://127.0.0.1:8765")
    args = parser.parse_args(argv)
    if args.command == "simulate":
        from .simulate import main as simulate_main

        simulate_main(args)
        return
    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", DEFAULT_PORT)
    logs = getattr(args, "logs", DEFAULT_LOGS)
    server = serve(host, port, logs)
    print(f"[pbo] MIRAGE preference BO on http://{host}:{server.server_address[1]}, logs in {logs}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
