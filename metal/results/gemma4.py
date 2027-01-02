"""Build or verify the in-process Gemma figures from the published timing aggregates."""
import argparse
import csv
from math import isclose, isfinite
from pathlib import Path

from .overview import COLORS, _canvas

DATA = Path(__file__).resolve().parents[1] / "docs" / "gemma4-data"
PROFILES = {"Standard": COLORS["exact"], "Turbo": COLORS["turbo"]}


def pair(rows, target, group, *, expanded=False):
    """Compare the two Japanese drafts with Turbo calibrated on the target itself."""
    if expanded:
        dataset, seeds = "expanded", "0+12345"
        turns = 36 if group.endswith("-free") else 60
    else:
        dataset, seeds, turns = "paired", "0+0", 20
    result = []
    for name in PROFILES:
        expected = dict(target=target, profile=name, teacher=target if name == "Turbo" else "",
                        draft="japanese", group=group, set=dataset, seed_offsets=seeds)
        matches = [row for row in rows if all(row[k] == v for k, v in expected.items())]
        if len(matches) != 1 or any(int(matches[0][k]) != turns for k in ("turns", "completed")):
            raise ValueError(f"Expected one complete {turns}-reply row for {expected}")
        row = matches[0]
        # Recompute both rates before rounding. The CSV stores eight significant digits.
        sample = {"rate": int(row["decode_ids"]) / float(row["decode_s"]),
                  "prefill": int(row["first_ids"]) / float(row["first_s"])}
        for key, value in sample.items():
            if not isclose(value, float(row[key]), rel_tol=1e-6):
                raise ValueError(f"Inconsistent {key} for {expected}")
        sample.update(two_s=float(row["two_s"]), body_ms=float(row["body_ms"]))
        if any(not isfinite(v) or v <= 0 for v in sample.values()):
            raise ValueError(f"Invalid measurements for {expected}")
        result.append(sample)
    return result


def bars(svg, label, x, y, right, values, maximum, pattern):
    for i, (color, value) in enumerate(zip(PROFILES.values(), values, strict=True)):
        width = (right - x - 88) * value / maximum
        top = y + 36 * i
        svg.append(f'<rect x="{x}" y="{top}" width="{width:.2f}" height="18" rx="4" fill="{color}"/>')
        label(right, top + 17, format(value, pattern), 23, color, 700, "end")


def rule(svg, y):
    svg.append(f'<path d="M36 {y}H964" stroke="#324961"/>')


def finish(svg):
    return "\n".join([*svg, "</g>", "</svg>", ""])


def profiles(rows):
    all_turns = pair(rows, "oQ4e", "32", expanded=True)
    free = pair(rows, "oQ4e", "32-free", expanded=True)
    title = "Japanese dialogue at 32K"
    desc = "Gemma 4 31B IT (oQ4e). " + " ".join(
        f'{name} generated {row["rate"]:.2f} tok/s overall and {subset["rate"]:.2f} tok/s on the 36 free-form replies. '
        f'The first two replies took {row["two_s"]:.2f} s on average. '
        f'Median time to first text on follow-ups was {row["body_ms"]:.1f} ms.'
        for name, row, subset in zip(PROFILES, all_turns, free, strict=True))
    svg, label = _canvas(title, desc, 436)
    label(36, 48, title, 33, "#ffffff", 700)
    label(36, 82, "Gemma 4 31B IT (oQ4e)   ·   M5 Ultra (80 GPU cores)   ·   6 roles × 2 seeds × 5 turns", 20)
    rate_max = max(row["rate"] for row in all_turns + free)
    for y, metric in ((137, "Decode"), (260, "Time")):
        label(36, y - 16, metric, 19)
        rule(svg, y)
        for i, (name, color) in enumerate(PROFILES.items()):
            label(36, y + 37 + 36 * i, name, 23, color, 600)
    for x, y, title, unit, sample, key, pattern in (
        (215, 137, "All 60 replies", "tok/s  ↑", all_turns, "rate", ".2f"),
        (612, 137, "36 free-form replies", "tok/s  ↑", free, "rate", ".2f"),
        (215, 260, "First two replies", "s  ↓", all_turns, "two_s", ".2f"),
        (612, 260, "First text on later turns", "ms  ↓", all_turns, "body_ms", ".1f"),
    ):
        label(x, y - 16, title, 23, "#ffffff", 700)
        label(x + 349, y - 16, unit, 19, align="end")
        values = [row[key] for row in sample]
        bars(svg, label, x, y + 20, x + 349, values, rate_max if key == "rate" else max(values), pattern)
    rule(svg, 358)
    label(36, 389, "First two replies include prefill (mean of 12 chats). Later turns show median time to first text.", 19)
    label(36, 416, "Decode excludes the first token of each reply. Times exclude model load and warm-up.", 18)
    return finish(svg)


def throughput(rows):
    groups = [(model, length, pair(rows, model, length))
              for model, length in (("IT", "32"), ("oQ4e", "16"), ("oQ4e", "32"))]
    title = "Japanese chat throughput"
    desc = "Gemma 4 31B IT. Prefill and decode in tokens per second, respectively. " + " ".join(
        f'{model} {length}K {name} {row["prefill"]:,.0f} and {row["rate"]:.2f}.'
        for model, length, data in groups for name, row in zip(PROFILES, data, strict=True))
    svg, label = _canvas(title, desc, 468)
    label(36, 47, title, 33, "#ffffff", 700)
    label(962, 45, "Gemma 4 31B IT   ·   M5 Ultra (80 GPU cores)", 20, align="end")
    label(36, 99, "Target", 19)
    label(142, 99, "Profile", 19)
    for i, (model, length, _) in enumerate(groups):
        top = 117 + 99 * i
        rule(svg, top)
        label(36, top + 40, model, 25, "#ffffff", 700)
        label(36, top + 71, f"{length}K", 21)
        for j, (name, color) in enumerate(PROFILES.items()):
            label(142, top + 38 + 36 * j, name, 22, color, 600)
    for x, key, heading, pattern in ((302, "prefill", "Prefill", ",.0f"), (654, "rate", "Decode", ".2f")):
        label(x, 99, heading, 24, "#ffffff", 700)
        label(x + 307, 99, "tok/s  ↑", 19, align="end")
        maximum = max(row[key] for _, _, data in groups for row in data)
        for i, (_, _, data) in enumerate(groups):
            bars(svg, label, x, 138 + 99 * i, x + 307, [row[key] for row in data], maximum, pattern)
    rule(svg, 414)
    label(36, 448, "Two roles × 5 turns × 2 passes. Turbo uses an Assistant calibrated on the target shown.", 19)
    return finish(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write into a new directory. By default check the published SVGs.")
    args = parser.parse_args()
    with (DATA / "timings.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    charts = {"profiles.svg": profiles(rows), "throughput.svg": throughput(rows)}
    if args.out:
        args.out.mkdir(parents=True)
    for name, svg in charts.items():
        if args.out:
            (args.out / name).write_text(svg, encoding="utf-8")
        elif (DATA / name).read_text(encoding="utf-8") != svg:
            raise SystemExit(f"Regenerate {name} from timings.csv")


if __name__ == "__main__":
    main()
