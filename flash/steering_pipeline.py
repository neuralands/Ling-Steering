import asyncio
import copy
import hashlib
import json
import os
import uuid
from pathlib import Path

import turn_guard
from steering_settings import TARGETS, VERSION, PhaseParams, advance_history, selector
from paragraph_filter import closed_thought
from retention import CLOSE, STOPS, digest, flat_ids, retain

OPEN = 156903
TOOL = 156896
CHUNK = 4096
_NAMESPACE = uuid.uuid4().hex


def validate(request):
    if (
        request.n != 1
        or request.logprobs
        or any(
            getattr(request, k, None)
            for k in (
                "return_hidden_states",
                "return_routed_experts",
                "return_meta_info",
                "return_sampling_mask",
                "return_token_ids",
                "return_output_ids_in_sglext",
                "max_thinking_tokens",
                "ignore_eos",
                "min_tokens",
                "stop_regex",
                "response_format",
                "regex",
                "ebnf",
            )
        )
    ):
        return "Steering supports one standard chat response."
    if getattr(request, "seed", None) is not None:
        return "Explicit sampling seeds are unsupported with two-stage generation."
    if request.tool_choice not in (None, "none", "auto"):
        return "Steering supports auto or disabled tool choice."
    if (getattr(request, "chat_template_kwargs", None) or {}).get("enable_thinking") is False:
        return "Steering requires thinking enabled."
    return None


def cache_domain(salt):
    return _NAMESPACE + "-" + hashlib.sha256((salt or "").encode()).hexdigest()


def check_hit(meta, limit):
    hit = meta["cached_tokens"]
    if not isinstance(hit, int) or not 0 <= hit <= limit or hit % CHUNK:
        raise RuntimeError("Unaligned or out-of-range cache hit")


def _lookup(log, offset, rid):
    if not log.exists():
        return None
    with log.open("rb") as f:
        f.seek(offset)
        for line in f:
            if not line.endswith(b"\n"):
                break
            entry = json.loads(line)
            if entry["rid"] == rid:
                return entry


async def _phase(manager, request, http):
    custom = request.sampling_params["custom_params"]
    phase = custom["_steering_phase"]
    target = TARGETS[selector(custom)]
    log = Path(os.environ["STEERING_AUDIT"] + (".answers" if phase == "answer" else ""))
    offset = log.stat().st_size if log.exists() else 0
    request.return_prompt_token_ids = True
    it = manager.generate_request(request, http)
    try:
        out = await it.__anext__()
    finally:
        await it.aclose()
    if isinstance(out, list):
        if len(out) != 1:
            raise RuntimeError("Unexpected response count")
        out = out[0]
    meta = out["meta_info"]
    if meta["finish_reason"]["type"] == "abort":
        raise RuntimeError("Worker aborted a steering phase")
    ids, prompt = out["output_ids"], out["prompt_token_ids"]
    for _ in range(25):
        row = await asyncio.to_thread(_lookup, log, offset, meta["id"])
        if row:
            break
        await asyncio.sleep(0.02)
    else:
        raise RuntimeError("Missing worker receipt")
    if not (
        row["profile"] == "chunk128"
        and row["control"] == int(custom.get("recheck_control", 1))
        and row.get("thinking_history") == custom.get("thinking_history")
        and row["enabled"]
        and row["pipeline"] == "steering"
        and row["phase"] == phase
        and row["steering_version"] == VERSION
        and row["target"] == target
        and not row["retractions"]
        and row["prompt"] == len(prompt) == meta["prompt_tokens"]
        and row["generated"] == len(ids) == meta["completion_tokens"]
        and row["prompt_hash"] == digest(prompt)
        and row["output_hash"] == digest(ids)
        and row["immediate"] == [ids[i] == target for i, _ in row["edits"]]
    ):
        raise RuntimeError("Steering receipt mismatch")
    return out, row


def clean_content(tokenizer, ids, text, edits, stops):
    if not edits:
        return ids, text, {}

    tool = TOOL in ids
    end = ids.index(TOOL) if tool else len(ids)
    if not tool and ids and ids[-1] in stops:
        end -= 1
    prefix = ids[:end]
    original = tokenizer.decode(prefix, skip_special_tokens=False)
    suffix = text[len(original) :]
    if (
        edits[-1][0] > end
        or "<tool_call>" in original
        or not text.startswith(original)
        or (tool and not suffix.startswith("<tool_call>"))
        or (
            not tool and suffix and suffix != tokenizer.decode(ids[end:], skip_special_tokens=False)
        )
    ):
        return ids, text, {"status": "boundary_preserved"}
    kept, report = retain(tokenizer, prefix, edits)
    if kept == prefix:
        return ids, text, report
    cleaned = tokenizer.decode(kept, skip_special_tokens=False)
    if "<tool_call>" in cleaned:
        return ids, text, {"status": "boundary_preserved"}
    return kept + ids[end:], cleaned + suffix, report


def _record(first, second, report, content, cleanup, removed):
    regions = report.get("regions", [])
    entry = {
        "pipeline": "steering",
        "steering_version": content["steering_version"],
        "content_target": content["target"],
        "content_edits": content["edits"],
        "content_immediate": content["immediate"],
        "content_cleanup": cleanup.get("status", "unchanged"),
        "content_removed": removed,
        "content_gate": [r["kind"] for r in cleanup.get("regions", [])],
        "rid": first["id"],
        "second_id": second["id"],
        "cleanup": report.get("status", "unchanged"),
        "removed": report.get("removed", 0),
        "gate": [r["kind"] for r in regions],
        "immediate": [r["immediate_close"] for r in regions],
        "think": first["completion_tokens"] - 1,
        "retained": second["prompt_tokens"] - first["prompt_tokens"] - 1,
        "answer": second["completion_tokens"],
        "first_hit": first["cached_tokens"],
        "second_hit": second["cached_tokens"],
        "prompt": first["prompt_tokens"],
    }
    with open(os.environ["STEERING_AUDIT"] + ".paired", "a") as f:
        f.write(json.dumps(entry) + "\n")


def _copy_request(request):
    ids = getattr(request, "input_ids", None)
    if flat_ids(ids):
        return copy.deepcopy(request, {id(ids): ids.copy()})
    return copy.deepcopy(request)


async def generate(manager, request, http, *, force_rebuild=False, on_thinking=None, chat=None):
    params = request.sampling_params
    custom = params.get("custom_params") or {}
    control = int(custom.get("recheck_control", 1))
    if str(custom.get("recheck_control", 1)) == "0" or any(
        getattr(request, k, None) for k in ("image_data", "audio_data", "video_data")
    ):
        it = manager.generate_request(request, http)
        try:
            return await it.__anext__()
        finally:
            await it.aclose()
    previous = ()
    if chat is not None and getattr(chat, "messages", None):
        history, previous = await asyncio.to_thread(
            turn_guard.context, manager.tokenizer, chat.messages, custom.get("thinking_history")
        )
        control = 2
        custom = dict(custom, recheck_control=control, thinking_history=history)
    cap = params["max_new_tokens"]
    stops = list(params.get("stop_token_ids") or [])
    if 156895 not in stops:
        stops.append(156895)
    if (
        request.stream
        or params.get("n", 1) != 1
        or any(
            getattr(request, k, None)
            for k in ("image_data", "audio_data", "video_data", "input_embeds", "session_params")
        )
    ):
        raise ValueError("Steering needs one buffered text generation per phase.")
    if (
        any(
            params.get(k)
            for k in (
                "ignore_eos",
                "min_new_tokens",
                "structural_tag",
                "json_schema",
                "ebnf",
                "regex",
                "stop_regex",
            )
        )
        or params.get("sampling_seed") is not None
    ):
        raise ValueError("Unsupported sampling extension")
    if not isinstance(cap, int) or not 1 <= cap <= 131072:
        raise ValueError("Invalid generation budget")
    if CLOSE in stops or params.get("skip_special_tokens"):
        raise ValueError("Keep special tokens enabled. Steering controls when thinking ends.")

    first = _copy_request(request)
    first.cache_salt = cache_domain(getattr(request, "cache_salt", None))
    first.sampling_params.update(
        stop_token_ids=stops + [CLOSE],
        custom_params=PhaseParams(custom, recheck_control=control, _steering_phase="think"),
    )
    one, receipt = await _phase(manager, first, http)
    prefix, ids = one["prompt_token_ids"], list(one["output_ids"])
    m1 = one["meta_info"]
    if not prefix or prefix[-1] != OPEN or len(ids) > cap:
        raise RuntimeError("Expected a Ling thinking prompt within budget")
    limit = ((len(prefix) - 1) // CHUNK) * CHUNK
    check_hit(m1, limit)
    if control == 2:
        m1["thinking_history"] = advance_history(custom["thinking_history"], ids)
    if TOOL in ids:
        return {**one, "meta_info": {**m1, "reasoning_tokens": ids.index(TOOL)}}
    if not ids or ids[-1] != CLOSE:
        if CLOSE in ids:
            raise RuntimeError("Worker continued past the thinking stop")
        return one
    if any(t in STOPS for t in ids[:-1]):
        raise RuntimeError("Unexpected control token before closing")
    retained, report = await asyncio.to_thread(
        closed_thought, manager.tokenizer, ids[:-1], receipt["edits"], previous
    )
    closed = retained + [CLOSE]
    text = manager.tokenizer.decode(closed, skip_special_tokens=False)
    remaining = cap - len(ids)
    if not remaining:
        return {
            **one,
            "text": text,
            "output_ids": closed,
            "meta_info": {
                **m1,
                "finish_reason": {"type": "length", "length": cap},
                "reasoning_tokens": len(ids),
            },
        }
    if http is not None and await http.is_disconnected():
        raise asyncio.CancelledError()

    if on_thinking is not None and retained:
        on_thinking({
            "text": text,
            "output_ids": closed,
            "meta_info": {**m1, "reasoning_tokens": len(ids)},
        })

    second = _copy_request(request)
    second.rid = uuid.uuid4().hex
    second.text = None
    if type(prefix) is not list:
        prefix = list(prefix)
    second.input_ids = prefix + closed
    second.require_reasoning = False
    second.cache_salt = uuid.uuid4().hex if force_rebuild else first.cache_salt
    second.sampling_params.update(
        max_new_tokens=remaining,
        stop_token_ids=stops,
        custom_params=PhaseParams(
            custom, recheck_control=control, _steering_phase="answer", _steering_limit=limit
        ),
    )
    two, content = await _phase(manager, second, http)
    m2 = two["meta_info"]
    check_hit(m2, 0 if force_rebuild else limit)
    answer = list(two["output_ids"])
    if list(two["prompt_token_ids"]) != prefix + closed or len(answer) > remaining:
        raise RuntimeError("Answer prefix or token budget mismatch")
    visible, cleaned, cleanup = answer, two["text"], {}
    if content["edits"]:
        visible, cleaned, cleanup = await asyncio.to_thread(
            clean_content, manager.tokenizer, answer, two["text"], content["edits"], stops
        )
    _record(m1, m2, report, content, cleanup, len(answer) - len(visible))

    meta = {
        **m1,
        "reasoning_tokens": len(ids),
        "completion_tokens": len(ids) + len(answer),
        "finish_reason": m2["finish_reason"],
    }
    for key in list(meta):
        if key.startswith("spec_") or key in ("e2e_latency", "completion_tokens_wo_jump_forward"):
            meta.pop(key)
    return {**one, "text": text + cleaned, "output_ids": closed + visible, "meta_info": meta}
