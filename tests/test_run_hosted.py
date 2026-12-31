import subprocess
import sys
from pathlib import Path

from bench import run_hosted as H

ROOT = Path(__file__).resolve().parents[1]


def test_cost_uses_list_prices():
    u = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert H.cost("gpt-6.3-astra", u) == 48.0
    assert abs(H.cost("gemini-3.5-flash-lite", u) - 2.80) < 1e-9


def test_versions_differ_by_provider_not_by_tier():
    assert H.version("gpt-6-luna", "extract") != H.version("gemini-4-carbon", "extract")
    assert H.version("gpt-6-luna", "extract") == H.version("gpt-6.3-astra", "extract")


def test_rvl_is_refused():
    r = subprocess.run([sys.executable, "-m", "bench.run_hosted", "--model", "gpt-6-luna", "--job", "extract",
                        "--dataset", "rvl", "--split", "dev"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "locally only" in r.stderr
