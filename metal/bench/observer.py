"""Read the worker's message stream without modifying the client or inference."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.runtime import load


def strength(prompt):
    # A custom system prompt can precede this directive. Look beyond the
    # short fast path when it contains no complete directive.
    pattern = r"Reasoning strength: (\d+)\."
    return re.findall(pattern, prompt[:3000]) or re.findall(pattern, prompt)


def main():
    load(sys.argv.pop(1))
    import muse_inference
    from muse_inference import cli
    from muse_inference._vendor.llm_server.multiplexed_worker_client import MultiplexedWorkerClient

    out = Path(os.environ["GLIMMER_LOG"])
    (out / "loaded.txt").write_text(muse_inference.__file__)
    log = (out / "wire.jsonl").open("x", buffering=1)
    pending = {}

    def send(code, offset, result):
        start = time.monotonic()
        req = sys._getframe(1).f_locals["request"]
        if req.get("op") != "generate":
            return
        p = req["prompt"]
        row = {k: req.get(k) for k in ("temperature", "top_p", "top_k", "max_new_tokens",
                                       "seed", "session_id")}
        row.update(submitted=start, strength=strength(p),
                   ignore_eos=req.get("ignore_eos", False),
                   prompt_sha=hashlib.sha256(p.encode()).hexdigest())
        row["observe_us"] = round((time.monotonic() - start) * 1e6)
        pending[result.request_id] = row

    def receive(code, offset):
        frame = sys._getframe(1).f_locals
        msg, kind = frame["msg"], frame["kind"]
        key = msg.get("request_id")
        if key not in pending:
            return
        row = pending[key]
        if kind == "token" and msg.get("token"):
            row.setdefault("first_piece", time.monotonic())
        if kind in ("done", "error"):
            row["done"] = time.monotonic()
            for name in ("reused_prompt_tokens", "prefilled_prompt_tokens", "session_reset_reason",
                         "prefill_ms", "decode_ms", "total_ms", "completion_tokens", "prompt_tokens",
                         "finish_reason", "cancelled", "code", "m5_policy"):
                row[name] = msg.get(name)
            ids = msg.get("generated_token_ids")
            if ids is not None:
                row["ids"] = ids
                row["id_sha"] = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
            print(json.dumps(row, separators=(",", ":")), file=log)
            del pending[key]

    mon = sys.monitoring
    tool = next(i for i in (4, 3, 2, 1, 0, 5) if mon.get_tool(i) is None)
    mon.use_tool_id(tool, "glimmer-wire")
    for fn, event, cb in ((MultiplexedWorkerClient._submit, mon.events.PY_RETURN, send),
                          (MultiplexedWorkerClient._dispatch, mon.events.PY_START, receive)):
        mon.register_callback(tool, event, cb)
        mon.set_local_events(tool, fn.__code__, event)
    if os.getenv("GLIMMER_ONE_CAPTURE") == "1":
        from bench.one_capture import limited_server
        return limited_server()
    if "GLIMMER_VERIFY_DECODE" in os.environ:
        from bench.slot_control import controlled_server
        return controlled_server(int(os.environ["GLIMMER_VERIFY_DECODE"]))
    return cli.main()


if __name__ == "__main__":
    raise SystemExit(main())

