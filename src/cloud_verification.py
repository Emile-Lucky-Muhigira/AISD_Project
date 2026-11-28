"""Repeat anonymous cloud probes without credentials or writes to the service."""
import argparse
import json
import math
import statistics
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_URL = "https://elimusentry-emile-g4gpeherephabefh.southafricanorth-01.azurewebsites.net"

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        return None

def probe(url, samples=20):
    if not url.startswith("https://") or not 1 <= samples <= 100:
        raise ValueError("Use an HTTPS endpoint and 1 to 100 samples.")
    base = url.rstrip("/")
    opener = urllib.request.build_opener(NoRedirect)
    def request(path):
        try:
            with opener.open(path, timeout=30) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as error:
            return error.code, dict(error.headers), error.read()
    status, _, raw = request(base + "/healthz")
    health = json.loads(raw)
    if status != 200 or health.get("model_loaded") is not True:
        raise RuntimeError("Cloud model health check failed.")
    timings = []
    for _ in range(samples):
        start = time.perf_counter()
        status, _, raw = request(base + "/healthz")
        if status != 200 or json.loads(raw).get("model_loaded") is not True:
            raise RuntimeError("Health changed during measurement.")
        timings.append(round((time.perf_counter() - start) * 1000, 3))
    protected = {path: request(base + path)[0] for path in
                 ("/", "/api/config", "/api/cohorts", "/api/evidence", "/export.csv", "/processing.json", "/demo.csv")}
    status, headers, _ = request(base.replace("https://", "http://", 1) + "/")
    return dict(checked_at=datetime.now(timezone.utc).isoformat(), endpoint=base,
                scope="Client-observed sequential warm health GET latency; includes network/TLS; excludes inference. One warm-up request excluded.",
                samples=samples, milliseconds=timings, median_ms=statistics.median(timings),
                p95_nearest_rank_ms=sorted(timings)[math.ceil(.95 * samples) - 1],
                anonymous_statuses=protected,
                protected_routes_pass=all(code == 401 for code in protected.values()),
                http_status=status, http_location=headers.get("Location"),
                https_redirect_pass=status in (301, 302, 307, 308) and headers.get("Location", "").startswith(base))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = probe(args.url, args.samples)
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    if not result["protected_routes_pass"] or not result["https_redirect_pass"]:
        raise SystemExit(1)
