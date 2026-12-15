"""
Offline check: the list API only returns "my_forecasts" when with_cp=true is sent (found on the
first real run, 2026-12-16). Without that field every forecast would look like "予測なし".

Run from the repo root:  python tools/test_scoreboard_api.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scoreboard

scoreboard.PAUSE_SECONDS = 0
failures = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


class Resp:
    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data

    def raise_for_status(self):
        pass


class Session:
    """Like the real API: my_forecasts is only there with with_cp=true (or never, if broken)."""

    def __init__(self, status="closed", broken=False):
        self.status, self.broken = status, broken

    def get(self, url, params=None, headers=None, timeout=None):
        q = {"id": 2, "type": "binary", "status": self.status, "resolution": None,
             "scheduled_close_time": "2026-01-01T00:00:00Z"}
        if (params or {}).get("with_cp") == "true" and not self.broken:
            q["my_forecasts"] = {"history": [], "latest": {"forecast_values": [0.7, 0.3]}}
        return Resp({"next": None, "results": [{"id": 1, "title": "t", "question": q}]})


posts = scoreboard.fetch_posts("tok", "33228", session=Session())
check("with_cp=true is sent, so the forecast is read",
      posts[0]["question"].get("my_forecasts", {}).get("latest") is not None)


def raises(session):
    try:
        scoreboard.fetch_posts("tok", "33228", session=session)
    except Exception:
        return True
    return False


check("closed questions without the my_forecasts field: error, not 予測なし", raises(Session(broken=True)))
check("only open questions without the field: no error", not raises(Session(status="open", broken=True)))

os.environ["METACULUS_TOKEN"] = "offline-check-not-a-real-token"
os.environ.pop("METACULUS_TOKEN_SECONDARY", None)
real_get = scoreboard.requests.get
scoreboard.requests.get = Session(broken=True).get
with tempfile.TemporaryDirectory() as d:
    out = os.path.join(d, "s.md")
    real_fetch = scoreboard.fetch_posts
    scoreboard.fetch_posts = lambda token, t: real_fetch(token, t, session=Session(broken=True))
    code = scoreboard.main(["--tournament", "33228", "--output", out, "--json", os.path.join(d, "s.json")])
    check("main: non-zero exit and no file when the field is missing", code != 0 and not os.path.exists(out))
scoreboard.requests.get = real_get

print("\nfailures:", failures)
sys.exit(1 if failures else 0)
