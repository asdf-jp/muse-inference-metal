"""Partition generated IDs using the pinned parser, with no re-tokenization."""
from functools import lru_cache
import re
from muse_inference._vendor.glimmer.framing import body_spans, recipient_bodies, CONTROLS
from muse_inference._vendor.glimmer.tool_parsers.atem import parameter_value_spans

from bench.fixtures import sha, tokenizer


@lru_cache(1)
def controls():
    markers = {i: v.content for i, v in tokenizer().get_added_tokens_decoder().items()
               if v.special and v.content in CONTROLS}
    required = {"<|message|>", "<|eom|>", "<|eot|>"}
    if not required.issubset(markers.values()):
        raise ValueError("Wrong control tokens")
    return markers


def measure(tokens, row):
    if not all(0 <= i < 202048 for i in tokens):
        raise ValueError("Out-of-vocabulary generated token")
    tk, special = tokenizer(), controls()
    eos = tk.token_to_id("<|eot|>")
    cut = tokens.index(eos) + 1 if eos in tokens else len(tokens)
    ids = tokens[:cut]
    # Fixed budgets can stop in the *next* header. rc6 holds this suffix
    # back while streaming. Otherwise the batch parser can mistakenly
    # assign "assistant to" to the previous recipient. Keep the IDs within
    # the frame count and throughput denominator.
    eom, start_marker, message = (tk.token_to_id(f"<|{name}|>") for name in ("eom","start","message"))
    header_tail = 0
    for i in range(len(ids)-1, 0, -1):
        if ids[i] == message:
            break
        if ids[i-1] == eom and ids[i] == start_marker:
            header_tail = len(ids) - i
            ids = ids[:i]
            break
    # Decoding only at control-token boundaries keeps multi-ID Unicode intact.
    cursor = offset = 0
    pieces, edges = [], {0: 0}
    for j, t in enumerate(ids):
        if t not in special:
            continue
        chunk = tk.decode(ids[cursor:j+1], skip_special_tokens=False)
        if not chunk.endswith(special[t]):
            raise ValueError("Inconsistent control token")
        pieces.append(chunk)
        offset += len(chunk)
        edges[offset-len(special[t])] = j
        edges[offset] = cursor = j+1
    pieces.append(tk.decode(ids[cursor:], skip_special_tokens=False))
    text = "".join(pieces)
    edges[len(text)] = len(ids)
    protected = parameter_value_spans(text)
    hidden, body, raw = [], [], []
    count = dict(reason_tokens=0, answer_tokens=0, other_tokens=0)
    last = 0
    for header, start, end in recipient_bodies(text, protected):
        recipient = header.group(1)
        spans = list(body_spans(text, start, end, protected))
        s = "".join(text[a:b] for a, b in spans)
        key = ("reason_tokens" if recipient == "self" else
               "answer_tokens" if recipient in ("user", "commentary") else "other_tokens")
        if key == "answer_tokens":
            raw.append(s)
        if not s.strip():
            continue
        if key == "reason_tokens":
            hidden.append(s)
        if key == "answer_tokens":
            body.append(s.strip())
        for a, b in spans:
            if a not in edges or b not in edges or last > a or b < a:
                raise ValueError("Ambiguous channel boundary")
            count[key] += edges[b] - edges[a]
            last = b
    count["frame_tokens"] = cut - sum(count.values())
    count["after_eot"] = len(tokens) - cut
    if min(count.values()) < 0 or sum(count.values()) != len(tokens):
        raise ValueError("Channel counting mismatch")
    count["partial_header"] = header_tail
    count["answer_match"] = int(row["text_sha"] in {sha("\n\n".join(body)), sha("\n\n".join(raw))})
    count["reason_match"] = int(row["reason_sha"] == sha("\n".join(hidden)))
    count["quoted_question"] = None
    if "question_ok" in row:
        visible = "\n\n".join(body).strip()
        if visible.endswith("？") != row["question_ok"]:
            raise ValueError("Final punctuation disagrees with SSE")
        count["quoted_question"] = int(bool(re.search(r"？[」』”）]+$",visible)))
    return count
