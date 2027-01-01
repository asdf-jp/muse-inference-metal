"""Use one rc7 client for a local Glimmer or Gemma text server."""

import argparse
import sys

import httpx
from muse_inference import Client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port", type=int, required=True, help="Loopback port of the running server"
    )
    parser.add_argument("prompt", help="Single user message")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not args.prompt.strip():
        parser.error("Supply a valid port and a nonempty prompt")
    base = f"http://127.0.0.1:{args.port}"
    with httpx.Client(base_url=base, trust_env=False, timeout=15) as http:
        http.get("/health").raise_for_status()
        (model,) = http.get("/v1/models").raise_for_status().json()["data"]
    client = Client(base_url=base + "/v1", model=model["id"], timeout=300)
    result = client.chat(
        [{"role": "user", "content": args.prompt}],
        temperature=0.8,
        top_p=0.95,
        top_k=0,
        seed=831,
        max_tokens=2048,
    )
    (choice,) = result["choices"]
    print(choice["message"]["content"])
    print(model["id"], choice["finish_reason"], result["usage"]["total_tokens"], file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except httpx.HTTPError as exc:
        sys.exit(f"Local server error: {exc}")
