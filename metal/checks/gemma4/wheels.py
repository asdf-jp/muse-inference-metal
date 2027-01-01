"""Audit the locked Gemma wheels without installing, importing or extracting them."""

import argparse
import email
import re
import zipfile
from pathlib import Path, PurePosixPath

from audit_notices import NOTICES, PRIMARY, ROOT, canonical, checked, csv_file, sha


def pins(client=False):
    source = (
        Path(__file__).with_name("client.lock")
        if client
        else ROOT / "optimizations/gemma4/requirements.lock"
    )
    result = {}
    for line in source.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"(\S+)==(\S+) --hash=sha256:([0-9a-f]{64})", line)
        if not match or canonical(match[1]) in result:
            raise ValueError("Expected a single pinned wheel per package")
        result[canonical(match[1])] = match[2], match[3]
    return result


def inspect(cache, *, client=False):
    lock = pins(client)
    labels = []
    records = []
    for path in sorted(cache.glob("*.whl")):
        key = canonical(path.name.split("-")[0])
        if key not in lock:
            raise ValueError("Use a directory with only the locked Gemma wheels")
        version, digest = lock.pop(key)
        with zipfile.ZipFile(checked(path, digest)) as archive:
            members = archive.namelist()
            (meta,) = [
                p for p in members if p.count("/") == 1 and p.endswith(".dist-info/METADATA")
            ]
            headers = email.message_from_bytes(archive.read(meta))
            package = headers["Name"]
            if canonical(package) != key or headers["Version"] != version:
                raise ValueError(f"Wrong wheel metadata in {path.name}")
            declared = headers.get("License-Expression") or headers.get("License")
            if not declared:
                declared = " / ".join(
                    c.split(" :: ")[-1]
                    for c in headers.get_all("Classifier", [])
                    if c.startswith("License :: ") and not c.endswith("OSI Approved")
                )
            if not declared:
                raise ValueError(f"Check upstream terms for {package}")
            observed = set()
            for member in sorted(members):
                if member.endswith("/") or not (
                    ".dist-info/licenses/" in member
                    or NOTICES.match(PurePosixPath(member).name)
                    or member.endswith("/THIRD_PARTY_NOTICES")
                ):
                    continue
                data = archive.read(member)
                fingerprint = sha(data)
                observed.add(fingerprint)
                records.append(
                    dict(
                        package=package,
                        version=version,
                        file=member,
                        bytes=len(data),
                        sha256=fingerprint,
                    )
                )
            if not observed and key not in ("sentencepiece", "tokenizers"):
                raise ValueError(f"Check wheel notices for {package}")
            require = {
                "mlx": ["mlx"],
                "mlx-metal": ["mlx"],
                "muse-inference": ["muse", "executorch"],
            }
            for source in require.get(key, ()):
                text = (ROOT / "notices/inputs" / PRIMARY[source]).read_bytes()
                if sha(text) not in observed:
                    raise ValueError(f"Different {source} notice in {package}")
            labels.append(
                dict(
                    package=package,
                    version=version,
                    declared=" ".join(declared.split()),
                    source=f"https://pypi.org/project/{package}/{version}/",
                    file=path.name,
                    sha256=digest,
                    notice_hashes=len(observed),
                )
            )
    if lock:
        raise ValueError(f"Missing wheels: {sorted(lock)}")
    return labels, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="A new directory for CSV evidence")
    parser.add_argument("--client", action="store_true", help="Audit the separate SDK client lock")
    args = parser.parse_args()
    labels, records = inspect(args.wheels, client=args.client)
    args.out.mkdir(parents=True)
    csv_file(args.out, "wheels.csv", labels)
    csv_file(args.out, "wheel-files.csv", records)
    print(f"{len(labels)} pinned wheels and {len(records)} notice candidates")


if __name__ == "__main__":
    main()
