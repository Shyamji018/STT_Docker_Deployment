#!/usr/bin/env python3
"""Local 150-concurrent load test (mirrors run_stage_load_test.py)."""

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx


async def one(client: httpx.AsyncClient, url: str, path: Path, timeout: float):
    t0 = time.perf_counter()
    try:
        with path.open("rb") as f:
            r = await client.post(
                url,
                files={"audio": (path.name, f, "audio/wav")},
                timeout=timeout,
            )
        return {
            "file": path.name,
            "status": r.status_code,
            "latency_s": time.perf_counter() - t0,
            "text_len": len(r.text),
            "error": None,
        }
    except Exception as e:
        return {
            "file": path.name,
            "status": None,
            "latency_s": time.perf_counter() - t0,
            "text_len": 0,
            "error": f"{type(e).__name__}: {e}",
        }


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8080/transcribe/text")
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--concurrency", type=int, default=150)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--output", default="results_local.json")
    args = p.parse_args()

    files = sorted(Path(args.audio_dir).glob("*.wav"))
    if not files:
        raise SystemExit(f"No .wav in {args.audio_dir}")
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
    async with httpx.AsyncClient(limits=limits) as client:
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *(one(client, args.url, f, args.timeout) for f in files)
        )
        wall = time.perf_counter() - t0

    ok = [r for r in results if r["status"] == 200]
    fail = [r for r in results if r["status"] != 200]
    lats = sorted(r["latency_s"] for r in ok)

    print("=" * 70)
    print(f"Wall time:     {wall:.2f}s")
    print(f"Success:       {len(ok)}/{len(results)}")
    print(f"Failed:        {len(fail)}/{len(results)}")
    if lats:
        print(
            f"Latency (OK):  min={lats[0]:.3f}s  max={lats[-1]:.3f}s  "
            f"mean={statistics.mean(lats):.3f}s  median={statistics.median(lats):.3f}s"
        )
        p95 = lats[int(0.95 * len(lats)) - 1]
        print(f"               p95={p95:.3f}s")
    print(f"Throughput:    {len(ok) / wall:.2f} req/s (successful only)")
    if fail:
        print("\nFailures (first 10):")
        for r in fail[:10]:
            print(f"  {r['file']}: {r['error']}")
    print("=" * 70)

    Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"Results saved: {args.output}")

    if len(fail) > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
