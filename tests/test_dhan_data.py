import pandas as pd

from dhan_data import _standard_mcx_contract_mask


def test_standard_gold_excludes_named_subproducts():
    symbols = pd.Series([
        "GOLD-31DEC2026-FUT",
        "GOLDTEN-31DEC2026-FUT",
        "GOLDGUINEA-31DEC2026-FUT",
        "GOLD_31DEC2026_FUT",
    ])

    assert _standard_mcx_contract_mask(symbols, "GOLD").tolist() == [
        True, False, False, True
    ]


def test_standard_silver_excludes_mini_and_micro_symbols():
    symbols = pd.Series([
        "SILVER-05MAR2027-FUT",
        "SILVERM-05MAR2027-FUT",
        "SILVERMIC-05MAR2027-FUT",
    ])

    assert _standard_mcx_contract_mask(symbols, "SILVER").tolist() == [
        True, False, False
    ]



def test_dhan_requests_are_rate_spaced_but_network_calls_can_overlap(monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    import dhan_data

    starts = []
    active = 0
    max_active = 0
    guard = threading.Lock()

    class Response:
        status_code = 200
        headers = {}
        text = ""

        @staticmethod
        def json():
            return {"status": "success"}

    def fake_post(*args, **kwargs):
        nonlocal active, max_active
        with guard:
            starts.append(time.monotonic())
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.7)
        with guard:
            active -= 1
        return Response()

    monkeypatch.setattr(dhan_data, "_headers", lambda: {})
    monkeypatch.setattr(dhan_data.requests, "post", fake_post)
    monkeypatch.setattr(dhan_data, "_MIN_REQUEST_INTERVAL_SECONDS", 0.4)
    monkeypatch.setattr(dhan_data, "_LAST_REQUEST_AT", 0.0)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda n: dhan_data._post("/test", {"n": n}), (1, 2)))

    assert all(result["status"] == "success" for result in results)
    assert len(starts) == 2
    assert starts[1] - starts[0] >= 0.35
    assert max_active == 2
