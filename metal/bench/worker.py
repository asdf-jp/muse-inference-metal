"""One monitored worker group on an ephemeral loopback port per experiment."""
import csv
import fcntl
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
from threading import Event, Thread
import time
from contextlib import contextmanager

import httpx

from scripts.build import current
from scripts.core import PROJECT, WORKER, digest, save, stock
from scripts.runtime import arguments, environment
from . import pressure as mem


def package(work, kind):
    return stock() if kind == "official" else current(work, kind)[0]


@contextmanager
def exclusive(work):
    work.mkdir(exist_ok=True, parents=True)
    with (work / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        if port == 8082:
            raise RuntimeError("Refusing reserved port")
        return port


def check_child(parent, pkg, pte, context, cap, keep, capture, decode_control=None):
    child = int(subprocess.check_output(["pgrep", "-P", str(parent), "-f", WORKER]))
    if os.getpgid(child) != parent:
        raise RuntimeError("Unexpected native process group")
    args = subprocess.check_output(["ps", "-ww", "-p", str(child), "-o", "command="], text=True)
    expected = [str(pkg / "_native" / WORKER), f"--max_sessions={cap}", f"--max_inflight_requests={cap}",
                f"--max_decode_sequences={decode_control or cap}", f"--max_session_tokens={context}",
                f"--prefix_cache_entries={keep}", "--backend=mlx", "--dflash=true", "--dflash_n_draft=7",
                "--pte=" + str(pte), "--tokenizer=" + str((pkg / "tokenizers/glimmer_1_5").resolve())]
    if keep:
        expected.append(f"--prefix_capture_slots={int(capture)}")
    elif capture or "--prefix_capture_slots=" in args:
        raise RuntimeError("The official launcher omits capture slots when prefix storage is off")
    if not all((" " + s + " ") in (" " + args.strip() + " ") for s in expected):
        raise RuntimeError("Unexpected worker invocation: " + args)
    if "--kv_storage=" in args and "--kv_storage=none" not in args.split():
        raise RuntimeError("Unexpected KV storage")
    return child, args


@contextmanager
def server(folder, work, kind, pte, context, cap, keep, *, capture=False, estimate=40,
           frozen=None, trace=None, decode_control=None):
    """Hold exclusive(work) for the entire sequence including process shutdown."""
    pkg = frozen if frozen is not None else package(work, kind)
    native = pkg / "_native"
    port = free_port()
    base = f"http://127.0.0.1:{port}/v1"
    if capture and (kind, context, cap, keep) != ("official", 786432, 8, 1):
        raise ValueError("One capture slot is specific to the 512K stock experiment")
    if trace and (kind not in ("test-exact", "test-reference") or not all(
            k in {"OX_EVENTS", "OX_RAW", "OX_TEACHER"} for k in trace)):
        raise ValueError("Only validation builds can record native traces")
    env = environment(kind, folder / "cache")
    env["GLIMMER_LOG"] = str(folder)
    if trace:
        env.update(trace)
    if capture:
        env["GLIMMER_ONE_CAPTURE"] = "1"
    if decode_control is not None:
        if (kind not in ("official", "test-reference") or decode_control not in (1, 8)
                or (context, cap, capture) != (327680, 8, False) or keep not in (0,8) or frozen is not None):
            raise ValueError("Decode control is specific to the upstream scheduler check")
        env["GLIMMER_VERIFY_DECODE"] = str(decode_control)
    args = [sys.executable, "-I", "-B", str(PROJECT / "bench/observer.py"), str(pkg),
            *arguments(pte, port, context, cap, keep)]
    initial = mem.vm()
    level, swap0 = mem.pressure()
    limit = mem.budget(initial, level, capture, estimate, shutil.disk_usage(folder).free / mem.GiB)
    save(folder / "limits.json", dict(initial=initial, pressure=level, swap_mib=swap0,
                                      estimate=estimate, limit=limit))
    start = time.monotonic()
    logfile = folder / "server.log"
    with logfile.open("x") as stream:
        proc = subprocess.Popen(args, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True)
    halt, failures = Event(), []
    watch = child = None

    def stop(sig):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass

    def monitor():
        last_read = 0
        try:
            with (folder / "memory.csv").open("x", buffering=1) as f:
                writer = csv.writer(f)
                writer.writerow("clock physical rss level swap_mib disk free file compressed swapout_mib".split())
                while not halt.is_set():
                    stamp = time.monotonic()
                    phy, rss = mem.process_memory([proc.pid, child])
                    pressure, swap = mem.pressure()
                    disk = shutil.disk_usage(folder).free / mem.GiB
                    if phy > 85 or stamp - last_read >= 1 or not last_read:
                        sample = mem.vm()
                        last_read = stamp
                    writer.writerow([stamp, phy, rss, pressure, swap, disk, *sample])
                    if mem.exceeded(initial, sample, pressure, max(phy, rss), limit, disk, swap - swap0):
                        raise RuntimeError(("memory guard", phy, rss, pressure, swap - swap0, sample))
                    halt.wait(.1 if phy > 85 else .2)
        except Exception as err:
            if not halt.is_set():
                failures.append(repr(err))
                stop(signal.SIGINT)
                if not halt.wait(3):
                    stop(signal.SIGKILL)

    try:
        with httpx.Client(trust_env=False, timeout=2) as client:
            while time.monotonic() - start < 145:
                if proc.poll() is not None:
                    raise RuntimeError(logfile.read_text()[-1500:])
                try:
                    state = client.get(base + "/models")
                    if state.status_code == 200:
                        selected = state.json()["data"][0]
                        if selected["id"] != "glimmer_1_5" or selected["context_length"] != context:
                            raise RuntimeError("Unexpected model or context")
                        break
                except httpx.TransportError:
                    pass
                time.sleep(.2)
            else:
                raise TimeoutError(logfile)
        child, command = check_child(proc.pid, pkg, pte, context, cap, keep, capture, decode_control)
        if Path((folder / "loaded.txt").read_text()).parent != pkg:
            raise RuntimeError("Unexpected Python frontend")
        if kind in ("exact", "turbo"):
            boot_log = logfile.read_text(errors="replace")
            stamp = kind.title() + " GPU Apple M5 Ultra"
            count = 2 if kind == "turbo" else 0
            if (stamp not in boot_log or "cores=80 Apple10=1 NAX=1 route=validated-shapes" not in boot_log
                    or f"init: {count} built-in cache kernel chains for 'Apple M5 Ultra'" not in boot_log):
                raise RuntimeError("Missing M5 Ultra device or wrong kernel registry. See " + str(logfile))
        save(folder / "server.json", dict(kind=kind, executable=digest(native / WORKER),
             metallib=digest(native / "mlx.metallib"), package=str(pkg), port=port,
             context=context, cap=cap, keep=keep, capture=int(capture), command=command,
             load_s=time.monotonic() - start, pids=[proc.pid, child]))
        watch = Thread(target=monitor, daemon=True)
        watch.start()
        yield base
    finally:
        halt.set()
        if watch:
            watch.join(3)
        stop(signal.SIGINT)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            stop(signal.SIGKILL)
            proc.wait(timeout=5)
        if child:
            for i in range(100):
                if not alive(child):
                    break
                if i == 60:
                    stop(signal.SIGKILL)
                time.sleep(.05)
            else:
                failures.append("Native child still alive")
        save(folder / "stop.json", dict(exit=proc.returncode, errors=failures,
                                        seconds=time.monotonic() - start,
                                        stopped=not (alive(proc.pid) or (child and alive(child)))))
        if failures:
            raise RuntimeError(failures)

