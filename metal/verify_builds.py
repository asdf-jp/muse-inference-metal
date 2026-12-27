"""Audit separate builds and compare executable code against an optional second work root."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from scripts.build import current
from scripts.core import DEFAULT_WORK, LOCKFILES, VARIANTS, WORKER, check_python, stock
from scripts.native import check_binary


def code_digest(image):
    """Hash __TEXT,__text of a local thin arm64 Mach-O. Leave the signature intact."""
    magic, cpu = struct.unpack_from("<II", image)
    if (magic, cpu) != (0xfeedfacf, 0x0100000c):
        raise ValueError("Expected thin arm64 Mach-O")
    commands, = struct.unpack_from("<I", image, 16)
    offset = 32
    for _ in range(commands):
        cmd, size = struct.unpack_from("<II", image, offset)
        if size < 8 or offset + size > len(image):
            raise ValueError("Invalid load command")
        if cmd == 0x19:  # LC_SEGMENT_64
            n, = struct.unpack_from("<I", image, offset + 64)
            if 72 + 80*n > size:
                raise ValueError("Truncated section list")
            for i in range(n):
                row = offset + 72 + 80*i
                name, segment, _, length, start = struct.unpack_from("<16s16sQQI", image, row)
                if name.rstrip(b"\0") == b"__text" and segment.rstrip(b"\0") == b"__TEXT":
                    if not length or start + length > len(image):
                        raise ValueError("Invalid code section")
                    return hashlib.sha256(image[start:start+length]).hexdigest()
        offset += size
    raise ValueError("Code section not found")


def compare(work):
    records = {}
    packages = []
    for kind in VARIANTS:
        package, manifest = current(work, kind)
        packages.append(package)
        exe = package / "_native" / WORKER
        check_binary(exe, kind)
        image = exe.read_bytes()
        if b"/Users/" in image:
            raise ValueError("Unexpected local path in worker")
        records[kind] = {
            "worker": manifest["worker"], "metallib": manifest["metallib"],
            "text": code_digest(image), "inputs": manifest["inputs"],
        }
    first, second = packages
    for f in first.rglob("*"):
        peer = second / f.relative_to(first)
        if f.is_file() and peer.is_file() and f.samefile(peer):
            raise ValueError(f"Hardlinked package files: {f} and {peer}")
    left, right = records.values()
    if left["text"] == right["text"] or any(left["inputs"][k] != right["inputs"][k] for k in LOCKFILES):
        raise ValueError("Expected different programs built from the same dependency locks")
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=DEFAULT_WORK)
    p.add_argument("--other", type=Path, help="Another clean build using the same checkout and SDK")
    a = p.parse_args()
    check_python()
    stock()
    result = compare(a.work)
    if a.other:
        if a.other.resolve() == a.work.resolve():
            p.error("Use a different work directory")
        other = compare(a.other)
        for kind in VARIANTS:
            for key in ("text", "metallib", "inputs"):
                if result[kind][key] != other[kind][key]:
                    raise ValueError(f"{kind} changed: {key}")
            result[kind]["same_worker_bytes"] = result[kind]["worker"] == other[kind]["worker"]
    print(json.dumps({k: {name: v for name, v in data.items() if name != "inputs"}
                      for k, data in result.items()}, indent=2))


if __name__ == "__main__":
    main()
