#!/usr/bin/env python3
"""
Staging load test — uses httpx async with a large connection pool.

Do NOT use requests + ThreadPoolExecutor for 150+ concurrent uploads:
urllib3 default pool size (10) causes ConnectTimeout / ReadTimeout even when
the server is healthy (verified: staging 150/150 from EC2 with this script).
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx


async def one(client: httpx.AsyncClient, url: str, path: Path, timeout: float, idx: int, total: int):
    t0 = time.perf_counter()
    try:
        with path.open("rb") as f:
            r = await client.post(
                url,
                files={"audio": (path.name, f, "audio/wav")},
                timeout=timeout,
            )
        lat = time.perf_counter() - t0
        status = "OK" if r.status_code == 200 else "FAIL"
        print(f"  [{idx}/{total}] {status} {path.name} status={r.status_code} {lat:.3f}s")
        return {
            "file": path.name,
            "status": r.status_code,
            "latency_s": lat,
            "error": None if r.status_code == 200 else r.text[:200],
        }
    except Exception as e:
        lat = time.perf_counter() - t0
        print(f"  [{idx}/{total}] FAIL {path.name} status=None {lat:.3f}s")
        print(f"         error: {type(e).__name__}: {e}")
        return {
            "file": path.name,
            "status": None,
            "latency_s": lat,
            "error": f"{type(e).__name__}: {e}",
        }


async def main():
    p = argparse.ArgumentParser(description="Concurrent STT load test (httpx async)")
    p.add_argument("--url", required=True)
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--concurrency", type=int, default=150)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--output", default="results.json")
    args = p.parse_args()

    files = sorted(Path(args.audio_dir).glob("*.wav"))
    if not files:
        print(f"No .wav in {args.audio_dir}", file=sys.stderr)
        print("Run: bash load_test/prepare_load_test_audio.sh /tmp/load_test_150 150", file=sys.stderr)
        sys.exit(1)
    files = files[: args.concurrency]

    print(f"URL:         {args.url}")
    print(f"Audio dir:   {args.audio_dir}")
    print(f"Requests:    {len(files)}")
    print(f"Concurrency: {args.concurrency}")
    print(f"Timeout:     {args.timeout}s per request\n")

    limits = httpx.Limits(
        max_connections=args.concurrency + 50,
        max_keepalive_connections=args.concurrency + 50,
    )
    timeout = httpx.Timeout(args.timeout, connect=min(30.0, args.timeout))

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *(
                one(client, args.url, f, args.timeout, i + 1, len(files))
                for i, f in enumerate(files)
            )
        )
        wall = time.perf_counter() - t0

    ok = [r for r in results if r["status"] == 200]
    fail = [r for r in results if r["status"] != 200]
    lats = sorted(r["latency_s"] for r in ok)

    print("\n" + "=" * 70)
    print(f"Wall time:     {wall:.2f}s")
    print(f"Success:       {len(ok)}/{len(results)}")
    print(f"Failed:        {len(fail)}/{len(results)}")
    if lats:
        p95 = lats[max(0, int(0.95 * len(lats)) - 1)]
        p99 = lats[max(0, int(0.99 * len(lats)) - 1)]
        print(
            f"Latency (OK):  min={lats[0]:.3f}s  max={lats[-1]:.3f}s  "
            f"mean={statistics.mean(lats):.3f}s  median={statistics.median(lats):.3f}s"
        )
        print(f"               p95={p95:.3f}s  p99={p99:.3f}s")
    print(f"Throughput:    {len(ok) / wall:.2f} req/s (successful only)")
    if fail:
        print("\nFailures:")
        for r in fail[:10]:
            print(f"  {r['file']}: status={r['status']} error={r['error']}")
        if len(fail) > 10:
            print(f"  ... and {len(fail) - 10} more")
    print("=" * 70)

    Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"Results saved: {args.output}")

    if fail:
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
