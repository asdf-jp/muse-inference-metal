"""Recreate the notice inventory from the locked archives and wheels, offline."""
import argparse
import csv
import email
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parent
# Label the specific archive. Nested terms are recorded separately.
TERMS = {
    "executorch": "BSD-3-Clause (ExecuTorch)",
    "muse": "Apache-2.0",
    "stb": "MIT or public domain dedication",
    "flatbuffers": "Apache-2.0",
    "flatcc": "Apache-2.0 plus NOTICE (external files differ)",
    "gflags": "BSD-3-Clause",
    "json": "MIT for nlohmann/json library",
    "pocketfft": "BSD-3-Clause",
    "tokenizers": "BSD-3-Clause (Meta C++ tokenizers)",
    "mlx": "MIT",
    "FP16": "MIT",
    "FXdiv": "MIT",
    "cpuinfo": "BSD-2-Clause",
    "pthreadpool": "BSD-2-Clause",
    "eigen": "MPL-2.0 primarily, see separate exceptions and components",
    "abseil-cpp": "Apache-2.0",
    "pcre2": "BSD-3-Clause WITH PCRE2-exception, JIT BSD-2-Clause",
    "re2": "BSD-3-Clause",
    "sentencepiece": "Apache-2.0 plus bundled dependencies",
    "metal_cpp": "Apache-2.0 (C++ headers)",
    "fmt": "MIT with optional object-code exception",
}
EXTRA = {f"third_party/{part}/LICENSE" for part in ("absl","darts_clone","protobuf-lite","esaxx")}
PRIMARY = {"executorch":"ExecuTorch-BSD.txt","muse":"Apache-2.0.txt","mlx":"MLX-MIT.txt"}
NOTICES = re.compile(r"^(?:LICEN[CS]E|COPYING|NOTICE|COPYRIGHT|PATENTS)(?:$|[._-])", re.I)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or linked artifact: {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Artifact changed: {path}")
    return path


def csv_file(out, name, rows):
    with (out/name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def notices(file, key):
    def selected(name):
        p = PurePosixPath(name)
        if len(p.parts) < 2 or ".." in p.parts or p.is_absolute():
            return False
        return ((len(p.parts) == 2 and NOTICES.match(p.name)) or
                (key == "sentencepiece" and str(PurePosixPath(*p.parts[1:])) in EXTRA))
    data = {}
    if file.suffix == ".zip":
        with zipfile.ZipFile(file) as z:
            for i in z.infolist():
                if not i.is_dir() and selected(i.filename):
                    data[i.filename.split("/",1)[1]] = z.read(i)
    else:
        with tarfile.open(file) as t:
            for m in t:
                if m.isfile() and selected(m.name):
                    data[m.name.split("/",1)[1]] = t.extractfile(m).read()
    if not data or not all(x.strip() for x in data.values()):
        raise ValueError(f"Missing root terms for {file}")
    return dict(sorted(data.items()))


def source_inventory(cache, out):
    pins = json.loads((ROOT/"sources.lock.json").read_text())
    inputs = [(p["dir"].split("/")[-1], "src/"+p["dir"], p) for p in pins["upstream"]]
    inputs += [(k, "mlx-extra/"+p["dir"], p) for k,p in pins["mlx"].items()]
    rows, files, text, primary = [], [], [], {}
    for key, folder, p in inputs:
        data = notices(checked(cache/p["file"], p["sha256"]),key)
        rev = p.get("rev") or p.get("revision") or {"json":"v3.11.3","metal_cpp":"26"}[key]
        url = p["url"]
        if url.startswith("https://codeload.github.com/"):
            project = url.split("/tar.gz/")[0].replace("codeload.github.com","github.com")
            url = project+"/tree/"+rev
        rows.append(dict(component=folder, version=rev, terms=TERMS[key], source=url, archive=p["file"],
                         sha256=p["sha256"], notice_count=len(data)))
        for name,b in data.items():
            destination="native-inputs.txt"
            if key in PRIMARY and name=="LICENSE":
                destination=PRIMARY[key]
                primary[key]=b
                (out/destination).write_bytes(b)
            else:
                text.append(b"\n".join([f"--- {folder}/{name} ---".encode(),b"",b,b""]))
            files.append(dict(component=folder, source_file=name, bytes=len(b), sha256=sha(b), notice=destination))
    (out/"native-inputs.txt").write_bytes(b"\n".join(text))
    csv_file(out,"sources.csv",rows)
    csv_file(out,"source-files.csv",files)
    print(len(rows),"source archives,",len(files),"notice files")
    return primary


def canonical(name):
    return re.sub("[-_.]+","-",name).lower()


def wheel_inventory(cache, out, primary):
    pins={}
    for line in (ROOT/"requirements.lock").read_text().splitlines():
        if line.startswith("#") or not line:
            continue
        m=re.fullmatch(r"(\S+)==(\S+) --hash=sha256:([a-f0-9]{64})",line)
        if m is None:
            raise ValueError(line)
        name,version,checksum=m.groups()
        pins[canonical(name)]=(version,checksum)
    rows, notices = [], []
    for path in sorted(cache.glob("*.whl")):
        key=canonical(path.name.split("-")[0])
        if key not in pins:
            raise ValueError("Use a directory containing only the locked wheels")
        version, checksum=pins.pop(key)
        with zipfile.ZipFile(checked(path,checksum)) as z:
            meta,=[i for i in z.namelist() if i.count("/")==1 and i.endswith(".dist-info/METADATA")]
            fields=email.message_from_bytes(z.read(meta))
            name=fields["Name"]
            if canonical(name)!=key or fields["Version"]!=version:
                raise ValueError(path.name)
            label = fields.get("License-Expression") or fields.get("License")
            if not label:
                label = " / ".join(x.split(" :: ")[-1] for x in fields.get_all("Classifier",[])
                                   if x.startswith("License :: ") and not x.endswith("OSI Approved"))
            if not label:
                raise ValueError(f"Unclassified wheel {path.name}")
            if key=="muse-inference":
                lic=meta.split("/")[0]+"/licenses/LICENSE"
                vend,=[x for x in z.namelist() if x.endswith("muse_inference/_vendor/LICENSE")]
                if z.read(lic)!=primary["muse"] or z.read(vend)!=primary["executorch"]:
                    raise ValueError("Native and wheel notices diverge")
            entries=[a for a in sorted(z.namelist()) if not a.endswith("/") and (
                ".dist-info/licenses/" in a or NOTICES.match(PurePosixPath(a).name)
                or a.endswith("/THIRD_PARTY_NOTICES"))]
            if not entries and key != "tokenizers":
                raise ValueError("No wheel notice for "+name)
            for a in entries:
                data=z.read(a)
                notices.append(dict(package=name, version=version, file=a, bytes=len(data), sha256=sha(data)))
            rows.append(dict(package=name, version=version, declared=" ".join(label.split()),
                             source=f"https://pypi.org/project/{name}/{version}/", file=path.name,
                             sha256=checksum, notice_files=len(entries)))
    if pins:
        raise ValueError(f"Missing wheels {sorted(pins)}")
    csv_file(out,"wheels.csv",rows)
    csv_file(out,"wheel-files.csv",notices)
    print(len(rows),"wheels,",len(notices),"candidate notice files")



def affected_files(out):
    """The review column points to source notices, not a license for original work."""
    rows = []
    for group in ("optimizations/glimmer/exact", "optimizations/glimmer/turbo", "checks/reference", "checks/observe"):
        for part, spec in json.loads((ROOT/group/"layer.json").read_text()).items():
            for name, entry in spec["files"].items():
                src = entry.get("copy", f"{group}/{part}.patch")
                if "checkout" in entry:
                    src = "../" + entry["checkout"]
                op = "add" if entry["before"] is None else "change"
                if part == "python":
                    review = ("ExecuTorch" if name.startswith("_vendor/") else
                              "Muse" if name == "_glimmer_chat.py" else "project")
                elif name.startswith("backends/mlx/third-party/mlx/"):
                    review = "MLX"
                elif name.endswith(("ox_attn.h","MLXInterpreter.h")):
                    review = "ExecuTorch + MLX"
                elif name.endswith(("pair1.inc","q_reference.inc")):
                    review = "project calibration"
                elif name.endswith(("ox_scheduler.h","horizon_scheduler.h","m5ultra_registry.cpp")):
                    review = "ExecuTorch"
                else:
                    review = "project + ExecuTorch review" if "copy" in entry else "ExecuTorch"
                folder = "src/executorch/" if part == "native" else "overlay/muse_inference/"
                rows.append(dict(layer=group, action=op, target=folder+name, file=src,
                                 review=review, before=entry["before"], after=entry["after"]))
    p = json.loads((ROOT/"optimizations/glimmer/common/portable.json").read_text())
    for base in ("stock","exact"):
        rows.append(dict(layer="optimizations/glimmer/common/"+base, action="change",
                         target="src/executorch/backends/mlx/third-party/mlx/mlx/backend/metal/device.cpp",
                         file="optimizations/glimmer/common/native.patch",review="MLX", **p[base]))
    for name, target in (("one_capture", "one-capture launcher"), ("slot_control", "decode-limit control")):
        file = f"bench/{name}.py"
        rows.append(dict(layer="bench",action="adapt",target=target,file=file,
                         review="Muse",before="",after=sha((ROOT/file).read_bytes())))
    csv_file(out,"file-map.csv",rows)
    print(len(rows), "source mapping entries")


def build_evidence(work, out):
    """Count CMake dependencies. Link inputs do not imply surviving object code."""
    from collections import Counter
    import os
    import shlex
    from scripts.build import current
    with (out/"sources.csv").open() as f:
        names = sorted((x["component"] for x in csv.DictReader(f)), key=lambda v: (-len(v),v))
    deps, links = [], []
    for variant in ("exact","turbo"):
        folder, manifest = current(work, variant)
        root = folder.parents[1]
        build = root / "build"
        translation_units = list(build.rglob("*.o.d"))
        if not translation_units:
            raise ValueError("Expected Makefile dependency records in "+str(build))
        counts = Counter()
        by_file = {c:set() for c in names}
        expr = re.compile(re.escape(str(root)) + r"/((?:src|mlx-extra)/\S+)")
        for tu in translation_units:
            seen = set()
            for raw in expr.findall(tu.read_text()):
                rel = os.path.normpath(raw)
                for comp in names:
                    if rel.startswith(comp+"/"):
                        by_file[comp].add(rel)
                        seen.add(comp)
                        break
            counts.update(seen)
        for name in sorted(names):
            deps.append(dict(variant=variant,component=name,object_deps=counts[name],
                             files_seen=len(by_file[name]), total_depfiles=len(translation_units)))
        link, = build.rglob("muse_glimmer_batching_worker.dir/link.txt")
        words = shlex.split(link.read_text())
        kinds = set()
        for i, word in enumerate(words):
            if word.endswith(".a"):
                kinds.add(("archive",Path(word).name))
            elif word == "-framework":
                kinds.add(("framework",words[i+1]))
            elif word.startswith("-Wl,-framework,"):
                kinds.add(("framework",word.split(",")[-1]))
            elif word.startswith("-l") and len(word)>2:
                kinds.add(("library",word[2:]))
        for k,name in sorted(kinds):
            if not re.fullmatch(r"[A-Za-z0-9_+.-]+",name):
                raise ValueError(name)
            links.append(dict(variant=variant,kind=k,name=name))
        print(variant,manifest["worker"], len(translation_units),"depfiles,",len(kinds),"link inputs")
    csv_file(out,"build-inputs.csv",deps)
    csv_file(out,"link-inputs.csv",links)



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives",required=True,type=Path)
    parser.add_argument("--wheels",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--work",type=Path,help="Include CMake evidence from both normal builds")
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    primary=source_inventory(a.archives,a.out)
    wheel_inventory(a.wheels,a.out,primary)
    affected_files(a.out)
    if a.work:
        build_evidence(a.work.resolve(),a.out)


if __name__=="__main__":
    main()
