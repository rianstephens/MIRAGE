import http.client
import json
import threading
import urllib.error
import urllib.request

import pytest

from mirage_pbo.optimizer import Optimizer, Parameter
from mirage_pbo.server import serve
from mirage_pbo.simulate import run_http, run_local
from mirage_pbo.space import REGIONS, opacity12

FAST = {"num_restarts": 2, "raw_samples": 64}


def test_opacity12_matches_the_unity_mapping():
    space = opacity12()
    assert [p.name for p in space] == [*REGIONS, *(r + "_fade" for r in REGIONS)]
    assert all((p.low, p.high) == (0.0, 1.0) for p in space[:6])
    assert all((p.low, p.high) == (0.1, 1.0) for p in space[6:])


def test_pairs_are_in_bounds_and_distinct():
    optimizer = Optimizer(opacity12(), seed=3, initial_pairs=3, **FAST)
    for i in range(5):
        trial = optimizer.next_pair()
        assert trial.phase == ("sobol" if i < 3 else "eubo")
        for values in (trial.a, trial.b):
            assert all(p.low - 1e-9 <= v <= p.high + 1e-9 for v, p in zip(values, opacity12(), strict=True))
        assert trial.a != trial.b
        optimizer.record(i % 2 == 0)
    with pytest.raises(RuntimeError):
        optimizer.record(True)


def test_seed_reproduces_the_initial_design():
    first = [Optimizer(opacity12(), seed=5).next_pair().a for _ in range(2)]
    assert first[0] == first[1]


def test_learns_a_simulated_preference():
    parameters = [Parameter("x", -1, 1), Parameter("y", -1, 1), Parameter("fade", 0.1, 1)]
    result = run_local(16, seed=2, noise=0.02, parameters=parameters, target=[0.5, -0.5, 0.4], initial_pairs=4, **FAST)
    assert result["model_distance"] < 0.6 * result["random_distance"]


def post(url, payload=None):
    request = urllib.request.Request(
        url, data=json.dumps(payload or {}).encode(), method="POST", headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def test_http_protocol(tmp_path):
    server = serve("127.0.0.1", 0, tmp_path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with pytest.raises(urllib.error.HTTPError) as error:
            post(f"{url}/sessions", {"participant": "a name with spaces"})
        assert error.value.code == 400

        result = run_http(url, trials=5, seed=4, noise=0.05)
        assert result["best"]["comparisons"] == 5

        created = post(f"{url}/sessions", {"participant": "P01", "seed": 1, "trials": 2, "initial": 1})
        session = f"{url}/sessions/{created['session']}"
        pair = post(f"{session}/next")
        assert post(f"{session}/next") == pair  # repeated until answered
        with pytest.raises(urllib.error.HTTPError):
            post(f"{session}/choice", {"trial": pair["trial"] + 1, "choice": "left"})
        assert not post(f"{session}/choice", {"trial": pair["trial"], "choice": "right", "response_ms": 900})["done"]
        pair = post(f"{session}/next")
        assert post(f"{session}/choice", {"trial": pair["trial"], "choice": "left"})["done"]
        assert post(f"{session}/next")["done"]

        events = [json.loads(line) for line in (tmp_path / created["log"]).read_text().splitlines()]
        kinds = [event["event"] for event in events]
        assert kinds[0] == "session" and kinds.count("pair") == 2 and kinds.count("choice") == 2 and "best" in kinds
        first_choice = next(event for event in events if event["event"] == "choice")
        first_pair = next(event for event in events if event["event"] == "pair")
        # 'right' was chosen: the winner is the option shown on the right
        assert first_choice["winner"] == ("b" if first_pair["left_is_a"] else "a")
    finally:
        server.shutdown()
        server.server_close()


def test_kept_alive_connection(tmp_path):
    """Requests whose body the route does not use (next, unknown session) must not corrupt the next request on the connection"""
    server = serve("127.0.0.1", 0, tmp_path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=60)

    def request(path, payload):
        connection.request("POST", path, body=json.dumps(payload), headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, json.loads(response.read())

    try:
        status, created = request("/sessions", {"participant": "P02", "seed": 2, "trials": 2, "initial": 1})
        assert status == 200
        session = f"/sessions/{created['session']}"
        assert request("/sessions/missing/choice", {"trial": 0, "choice": "left"})[0] == 404
        for _ in range(2):
            status, pair = request(f"{session}/next", {})
            assert status == 200
            status, reply = request(f"{session}/choice", {"trial": pair["trial"], "choice": "left", "response_ms": 1.0})
            assert status == 200
        assert reply["done"]
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
