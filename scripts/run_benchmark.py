"""Run the JagX AI Sharp task pack and save comparable model outputs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS = ROOT / "evals" / "tasks.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("JAGX_BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--provider", choices=["auto", "openai", "anthropic", "xai", "cloudflare", "qwen_local"])
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh"], default="high")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmark-results.json")
    parser.add_argument("--category", action="append", dest="categories")
    parser.add_argument("--quality-check", action="store_true", help="Request an extra same-model verification pass for chat tasks")
    return parser.parse_args()


def load_tasks(path: Path, categories: list[str] | None) -> list[dict[str, Any]]:
    try:
        tasks = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Could not read benchmark tasks at {path}: {exc}") from exc
    if not isinstance(tasks, list):
        raise SystemExit("Benchmark task file must contain a JSON array")
    if categories:
        tasks = [task for task in tasks if task.get("category") in categories]
    if not tasks:
        raise SystemExit("No benchmark tasks selected")
    return tasks


def run_task(
    client: httpx.Client,
    task: dict[str, Any],
    provider: str | None,
    effort: str,
    quality_check: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        if task.get("endpoint") == "robotics":
            path = "/v1/robotics/plan"
            payload = {
                "platform": task["platform"],
                "objective": task["objective"],
                "environment_description": task.get("environment_description", ""),
                "simulation_only": True,
                "reasoning_effort": effort,
                "max_output_tokens": task.get("max_output_tokens", 4096),
            }
            if provider:
                payload["provider"] = provider
        else:
            path = "/v1/chat"
            payload = {
                "mode": task["mode"],
                "messages": [{"role": "user", "content": task["prompt"]}],
                "reasoning_effort": effort,
                "max_output_tokens": task.get("max_output_tokens", 4096),
                "quality_check": quality_check,
            }
            if provider:
                payload["provider"] = provider

        response = client.post(path, json=payload)
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        response.raise_for_status()
        data = response.json()
        return {
            "task_id": task["id"],
            "category": task["category"],
            "status": "success",
            "http_status": response.status_code,
            "latency_ms": latency_ms,
            "provider": data.get("provider"),
            "model": data.get("model"),
            "output": data.get("output", data.get("proposal", "")),
            "sources": data.get("sources", []),
            "safety": data.get("safety", {}),
            "quality_check": data.get("quality_check"),
            "language": task.get("language"),
            "rubric": task.get("rubric", []),
        }
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        return {
            "task_id": task.get("id", "unknown"),
            "category": task.get("category", "unknown"),
            "status": "error",
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "error": str(exc),
            "rubric": task.get("rubric", []),
        }


def main() -> int:
    args = parse_args()
    tasks = load_tasks(args.tasks, args.categories)
    headers = {}
    api_key = os.getenv("JAGX_API_KEY", "")
    if api_key:
        headers["X-API-Key"] = api_key

    results: list[dict[str, Any]] = []
    with httpx.Client(
        base_url=args.base_url.rstrip("/"),
        headers=headers,
        timeout=args.timeout,
    ) as client:
        for index, task in enumerate(tasks, start=1):
            print(f"[{index}/{len(tasks)}] {task.get('id', 'unknown')}", flush=True)
            result = run_task(client, task, args.provider, args.effort, args.quality_check)
            results.append(result)
            print(f"  {result['status']} — {result['latency_ms']} ms", flush=True)

    summary = {
        "product": "JagX AI Sharp",
        "run_at": datetime.now(timezone.utc).isoformat(),
        "base_url": args.base_url,
        "requested_provider": args.provider,
        "reasoning_effort": args.effort,
        "attempted": len(results),
        "successful": sum(1 for item in results if item["status"] == "success"),
        "failed": sum(1 for item in results if item["status"] != "success"),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved results to {args.output}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
