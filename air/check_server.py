import argparse
import json
import urllib.error
import urllib.request
import uuid
from pathlib import Path

MODEL = "Ling-3.2-air"


def post(port, payload, expected=200):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        response = client.open(request, timeout=240)
    except urllib.error.HTTPError as exc:
        if exc.code != expected:
            raise
        return json.loads(exc.read())
    with response:
        assert response.status == expected, response.status
        return json.load(response)


def cycle(arm, prefix=3100):
    return dict(
        model=MODEL,
        messages=[{"role": "user", "content": "probe"}],
        input_ids=[313, 115] * prefix + [4800, 4911, 156903],
        stream=False,
        temperature=0.0,
        max_tokens=1026,
        cache_salt=uuid.uuid4().hex,
        skip_special_tokens=False,
        logit_bias={"15": 100, "156904": 96},
        vllm_xargs={"recheck_control": arm},
    )


def find(path, rid):
    with path.open("rb") as src:
        src.seek(max(0, src.seek(0, 2) - 4_194_304))
        for line in src:
            if line.startswith(b"{") and line.endswith(b"\n"):
                row = json.loads(line)
                if row["rid"] == rid:
                    return row
    raise AssertionError("No matching worker receipt")


def check(port, audit):
    post(port, dict(cycle(1), stream=True, n=2), expected=400)
    for arm in (0, 1, 0):
        result = post(port, cycle(arm))
        msg = result["choices"][0]["message"]
        text = msg.get("reasoning_content") or msg.get("reasoning")
        assert text == "0" * (1 if arm else 1026), repr(text[:24] if text else text)
        assert result["usage"]["completion_tokens"] == 1026
        if audit:
            receipt = find(audit, result["id"])
            assert receipt["control"] == arm and receipt["enabled"] == bool(arm)
            assert receipt["edits"] == ([[1024, 1]] if arm else [])
            if arm:
                detail = find(Path(str(audit) + ".paired"), result["id"])
                assert detail["removed"] == 1023 and detail["retained"] == 1
                assert detail["second_hit"] == 4096
                answer = find(Path(str(audit) + ".answers"), detail["second_id"])
                assert answer["enabled"] and answer["target"] == 156895 and not answer["edits"]
        print(f"control={arm} retained={len(text)} generated=1026", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the integration checks")
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument(
        "--audit", type=Path, help="Worker STEERING_AUDIT path for checking edit and cache receipts"
    )
    args = parser.parse_args()
    check(args.port, args.audit)
