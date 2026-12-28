import json
from pathlib import Path

PROFILE = json.loads((Path(__file__).with_name("steering.json")).read_text())
DEFAULTS = {k: v for k, v in PROFILE["sampling"].items() if k != "seed"}
CAP = PROFILE["completion_limit"]
VERSION = "v2"
TARGETS = (None, 156904, 156895)


def selector(extra):
    if not int(extra.get("recheck_control", 1)):
        return 0
    return 2 if extra.get("_steering_phase") == "answer" else 1


def defaults(params, name):
    out = dict(params or {})
    for key, value in DEFAULTS.items():
        if out.get(key) is None:
            out[key] = value
    if out.get(name) is None:
        out[name] = CAP
    elif isinstance(out[name], int):
        out[name] = min(CAP, out[name])
    return out


def openai(data, *, chat):
    if not isinstance(data, dict):
        return data
    name = (
        "max_completion_tokens"
        if chat and data.get("max_completion_tokens") is not None
        else "max_tokens"
    )
    out = defaults(data, name)
    if chat and isinstance(out.get("messages"), list):
        opts = dict(out.get("chat_template_kwargs") or {})
        opts.setdefault("enable_thinking", True)
        opts.setdefault("preserve_thinking", True)
        out["chat_template_kwargs"] = opts
        messages = []
        for msg in out["messages"]:
            if isinstance(msg, dict) and msg.get("role") == "assistant" and "reasoning" in msg:
                msg = msg.copy()
                value = msg.pop("reasoning")
                if msg.get("reasoning_content") is None:
                    msg["reasoning_content"] = value
            messages.append(msg)
        out["messages"] = messages
    extra = out.pop("vllm_xargs", None)
    if extra is not None:
        if not isinstance(extra, dict):
            raise ValueError("vllm_xargs must be an object")
        raw = out.get("custom_params")
        if raw is not None and not isinstance(raw, dict):
            raise ValueError("custom_params must be an object")
        params = dict(raw or {})
        for key in ("recheck_control", "steering_version"):
            if key in extra:
                value = extra[key]
                if key in params and str(params[key]) != str(value):
                    raise ValueError(f"Conflicting Recheck options for {key}")
                params[key] = value
        if params:
            out["custom_params"] = params
    validate(out)
    return out


class PhaseParams(dict):
    pass


def validate(params):
    if params.get("steering_version", VERSION) != VERSION:
        raise ValueError("Only steering_version=v2 is supported")
    extra = params.get("custom_params")
    if extra is None:
        return
    if not isinstance(extra, dict):
        raise ValueError("custom_params must be an object")
    if not isinstance(extra, PhaseParams) and any(
        k.startswith("_steering_") for k in extra
    ):
        raise ValueError("Reserved steering request parameter")
    if extra.get("steering_version", VERSION) != VERSION:
        raise ValueError("Only steering_version=v2 is supported")
    value = extra.get("recheck_control", 1)
    if type(value) not in (int, str) or value not in (0, 1, "0", "1"):
        raise ValueError("recheck_control must be 0 or 1")


def native(params):
    if isinstance(params, list):
        return [native(row) for row in params]
    out = defaults(params, "max_new_tokens")
    validate(out)
    if isinstance(out.get("custom_params"), PhaseParams):
        out["custom_params"] = dict(out["custom_params"])
    return out
