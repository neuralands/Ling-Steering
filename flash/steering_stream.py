import asyncio
import json
import logging
import time

from steering_pipeline import generate

HEARTBEAT = 10
CHUNK = 4096
log = logging.getLogger(__name__)


def _event(data):
    return "data: " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n\n"


def _pieces(value):
    for start in range(0, len(value), CHUNK):
        yield value[start : start + CHUNK]


def _tools(calls):
    for index, call in enumerate(calls or []):
        fn = call.function
        chunks = _pieces(fn.arguments or "")
        yield {"tool_calls": [{
            "index": index, "id": call.id, "type": "function",
            "function": {"name": fn.name, "arguments": next(chunks, "")},
        }]}
        for chunk in chunks:
            yield {"tool_calls": [{"index": index, "function": {"arguments": chunk}}]}


async def buffered_chat(service, adapted, request, http, wire, usage_options):
    include_usage, continuous = usage_options
    adapted.stream = False
    created = int(time.time())
    thinking = asyncio.get_running_loop().create_future()
    job = asyncio.create_task(generate(
        service.tokenizer_manager, adapted, http, chat=request,
        on_thinking=thinking.set_result if request.separate_reasoning and getattr(
            request, "stream_reasoning", True
        ) else None,
    ))
    waiting = {job, thinking}
    envelope = None
    sent = ""
    started = False
    usage = None

    def frame(delta, finish=None, matched=None):
        choice = {
            "index": 0, "delta": {"reasoning_content": None, **delta},
            "logprobs": None, "finish_reason": finish, "matched_stop": matched,
        }
        chunk = dict(envelope, choices=[choice])
        if include_usage or continuous:
            chunk["usage"] = usage if continuous else None
        return _event(chunk)

    try:
        while True:
            ready, _ = await asyncio.wait(
                waiting, timeout=HEARTBEAT, return_when=asyncio.FIRST_COMPLETED
            )
            if not ready:
                started = True
                yield ": keep-alive\n\n"
                continue

            final = job in ready
            item = job.result() if final else thinking.result()
            waiting = {job}
            if final:
                wire.observe(0, item)
            response = service._build_chat_response(request, [item], created, wire=wire)
            if not getattr(response, "choices", None):
                raise RuntimeError("Could not parse the buffered chat response")
            choice = response.choices[0]
            message = choice.message
            reasoning = message.reasoning_content or ""
            if not final and not reasoning:
                continue
            if not reasoning.startswith(sent):
                raise RuntimeError("Committed thinking changed during answer parsing")
            if include_usage or continuous:
                usage = response.usage.model_dump(mode="json", exclude_none=True)
            if envelope is None:
                envelope = dict(id=response.id, model=response.model, created=created,
                                object="chat.completion.chunk")
                started = True
                yield frame({"role": "assistant", "content": ""})
            elif response.id != envelope["id"]:
                raise RuntimeError("Chat response ID changed between phases")

            for piece in _pieces(reasoning[len(sent) :]):
                yield frame({"reasoning_content": piece})
            sent = reasoning
            if final:
                break

        for piece in _pieces(message.content or ""):
            yield frame({"content": piece})
        for delta in _tools(message.tool_calls):
            yield frame(delta)
        history = item["meta_info"].get("thinking_history")
        if history is not None:
            envelope["sglext"] = {"thinking_history": history}
        yield frame({}, choice.finish_reason, choice.matched_stop)
        envelope.pop("sglext", None)
        if include_usage:
            yield _event(dict(envelope, choices=[], usage=usage))
    except Exception as exc:
        if not started:
            raise
        log.exception("Buffered steering response failed")
        detail = str(exc) if isinstance(exc, ValueError) else "Buffered steering response failed"
        error = service.create_streaming_error_response(detail, "InternalServerError", 500)
        yield f"data: {error}\n\n"
    finally:
        job.cancel()
        await asyncio.gather(job, return_exceptions=True)
    yield "data: [DONE]\n\n"
