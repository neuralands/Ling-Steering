from steering_settings import CAP
from paragraph_filter import MIN_CHARS
from retention import CUE


def reasoning(message):
    value = message.get("reasoning_content") or message.get("reasoning") or ""
    return value if isinstance(value, str) else ""


def context(tokenizer, messages, supplied):
    previous = []
    rows = []
    for m in reversed(messages):
        role = m.get("role") if isinstance(m, dict) else m.role
        if role != "assistant":
            continue
        if isinstance(m, dict):
            text = reasoning(m)
        else:
            text = getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None)
            if not isinstance(text, str):
                text = reasoning(m.model_dump(exclude_none=True))
        if len(text) >= MIN_CHARS:
            previous.append(text)
        if supplied is None and len(rows) < 15:
            ids = tokenizer.encode(text, add_special_tokens=False)[:CAP] if text else []
            rows.append([len(ids), ids.count(CUE)])
    return (rows[::-1] if supplied is None else supplied), previous[::-1]
