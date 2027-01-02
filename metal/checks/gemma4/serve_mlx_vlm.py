"""Text benchmark adapter for MLX-VLM 0.8.6. Only affects this server process."""

import atexit
import hashlib
import json
import struct
import sys
from collections import Counter
from importlib.metadata import version


def text_only(messages):
    """Use the string branch of the unmodified template for single text parts."""
    result = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list) and len(content) == 1 and content[0].get("type") == "text":
            content = content[0]["text"]
        if not isinstance(content, str):
            raise ValueError("This benchmark accepts one text part per message")
        result.append(dict(message, content=content))
    return result


def template_adapter(render, audit=False):
    def apply(processor, messages, add_generation_prompt, tokenize=False, **kwargs):
        tokenizer = getattr(processor, "tokenizer", processor)
        prompt = render(tokenizer, text_only(messages), add_generation_prompt, tokenize=tokenize, **kwargs)
        if audit and isinstance(prompt, str):
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            digest = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
            print("Rendered IDs", len(ids), digest, flush=True)
        return prompt

    return apply


def install_block_walk(mtp, check=False):
    """Use upstream position-keyed categorical draws for one already-proposed tree path."""
    original = mtp._speculative_walk_batch_deferred_greedy
    counts = Counter()

    def walk(lm, target_hidden, draft_tokens, sampler, budgets, row_ids=None, base_positions=None):
        if len(budgets) != 1 or row_ids is None or base_positions is None:
            raise ValueError("Expected one sequence and a position-keyed sampler")
        target_tokens = mtp._positioned_target_tokens(
            lm, target_hidden, sampler, row_id=row_ids[0], base_position=base_positions[0]
        )
        if target_tokens is None:
            raise ValueError("Position-keyed target sampling unavailable")
        # The draft already exists. Discard draws beyond its first mismatch.
        answer = mtp._speculative_walk_batch(draft_tokens, target_tokens, budgets)
        counts["blocks"] += 1
        counts["accepted"] += answer[0][0]
        if check:
            other = original(lm, target_hidden, draft_tokens, sampler, budgets, row_ids, base_positions)
            counts["compared"] += 1
            counts["different"] += int(other != answer)
            if counts["blocks"] == 1 or counts["blocks"] % 25 == 0:
                print("Audited blocks", json.dumps(counts), flush=True)
        return answer

    mtp._speculative_walk_batch_deferred_greedy = walk
    atexit.register(lambda: print("Block verification", json.dumps(counts), flush=True))
    return counts


def main():
    if version("mlx-vlm") != "0.8.6":
        raise RuntimeError("The benchmark adapter requires mlx-vlm==0.8.6")
    from mlx_vlm import prompt_utils
    from mlx_vlm.server import main as serve

    def take(flag):
        if flag not in sys.argv:
            return False
        sys.argv.remove(flag)
        return True

    audit = take("--audit-comparison")
    prompt_utils.get_chat_template = template_adapter(prompt_utils.get_chat_template, audit)
    if take("--verify-block"):
        from mlx_vlm.speculative import mtp

        install_block_walk(mtp, check=audit)
    serve()


if __name__ == "__main__":
    main()
