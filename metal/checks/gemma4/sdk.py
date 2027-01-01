"""Optional client-only test in a separate OpenAI Python environment."""

import json
import sys

import httpx
import openai


def exercise(client, model):
    (entry,) = client.models.list().data
    assert entry.id == model
    params = dict(
        model=model,
        messages=[
            {"role": "system", "content": "短く答えてください。"},
            {"role": "user", "content": [{"type": "text", "text": "初雪を見た感想を一言で。"}]},
        ],
        temperature=0.8,
        top_p=0.95,
        seed=417,
        max_completion_tokens=96,
        extra_body={
            "top_k": 64,
            "session_id": "sdk",
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    create = client.chat.completions.create
    answer = create(**params)
    (choice,) = answer.choices
    assert choice.message.role == "assistant" and choice.message.content
    usage = answer.usage
    assert usage.prompt_tokens_details.cached_tokens == 0
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
    assert choice.finish_reason in ("stop", "length")
    text = []
    finish = None
    final = None
    with create(**params, stream=True, stream_options={"include_usage": True}) as stream:
        for chunk in stream:
            assert chunk.model == model
            if chunk.usage is not None:
                assert not chunk.choices and final is None
                final = chunk.usage
            else:
                (delta,) = chunk.choices
                if delta.delta.content:
                    text.append(delta.delta.content)
                if delta.finish_reason is not None:
                    assert finish is None
                    finish = delta.finish_reason
    assert "".join(text) == choice.message.content and finish == choice.finish_reason
    assert final.prompt_tokens_details.cached_tokens == usage.prompt_tokens
    assert final.total_tokens == usage.total_tokens
    try:
        create(**dict(params, model="unknown"))
    except openai.NotFoundError as e:
        assert e.status_code == 404 and e.code == "model_not_found"
    else:
        raise AssertionError("Expected a model mismatch")
    try:
        create(**params, response_format={"type": "json_object"})
    except openai.BadRequestError as e:
        assert e.status_code == 400 and e.code == "unsupported_parameter"
    else:
        raise AssertionError("Expected rejection of structured output")
    print(
        json.dumps(
            dict(
                event="sdk",
                version=openai.__version__,
                model=model,
                prompt=usage.prompt_tokens,
                generated=usage.completion_tokens,
                finish=finish,
                matched=True,
                cached=final.prompt_tokens_details.cached_tokens,
            )
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use active assertions")
    port, model = sys.argv[1:]
    with openai.OpenAI(
        base_url=f"http://127.0.0.1:{int(port)}/v1",
        api_key="local",
        http_client=httpx.Client(trust_env=False),
        timeout=120,
        max_retries=0,
    ) as client:
        exercise(client, model)
