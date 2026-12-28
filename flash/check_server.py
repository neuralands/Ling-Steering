import argparse
import json
import os
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "Ling-3.2-flash"


def post(port, payload, expected=200):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        response = client.open(request, timeout=900)
    except urllib.error.HTTPError as exc:
        if exc.code != expected:
            raise
        return json.loads(exc.read())
    with response:
        assert response.status == expected, response.status
        return json.load(response)


def cycle(arm, length):
    return dict(
        model=MODEL,
        messages=[{"role": "user", "content": "probe"}],
        input_ids=([313, 115] * (length // 2))[:length - 3] + [4800, 4911, 156903],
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


def check(port, audit, slots=2):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with client.open(f"http://127.0.0.1:{port}/server_info", timeout=10) as response:
        settings = json.load(response)
    expected = dict(tp_size=8, ep_size=8, max_running_requests=slots, context_length=524288,
                    kv_cache_dtype="fp8_e4m3", chunked_prefill_size=4096,
                    speculative_num_steps=3, speculative_eagle_topk=1,
                    speculative_num_draft_tokens=4)
    for key, value in expected.items():
        assert settings[key] == value, (key, settings[key], value)
    required_capacity = 983040 if slots == 2 else settings["context_length"]
    assert settings["max_total_num_tokens"] >= required_capacity
    post(port, dict(cycle(1, 6203), stream=True, n=2), expected=400)

    def probe(arm, length):
        result = post(port, cycle(arm, length))
        msg = result["choices"][0]["message"]
        text = msg.get("reasoning_content") or msg.get("reasoning")
        assert text == "0" * (1 if arm else 1026), repr(text[:24] if text else text)
        assert result["usage"]["completion_tokens"] == 1026
        history = (result.get("sglext") or {}).get("thinking_history")
        assert history == ([[1024, 0]] if arm else None), history
        if audit:
            receipt = find(audit, result["id"])
            assert receipt["profile"] == "chunk128"
            expected = 31 if os.getenv("SGLANG_CHUNK128_PONDERING", "1") == "1" else None
            assert receipt["pondering_threshold"] == expected
            assert receipt["prompt"] == length and not receipt["retractions"]
            assert receipt["control"] == (2 if arm else 0)
            assert receipt["enabled"] == bool(arm)
            assert receipt["thinking_history"] == ([] if arm else None)
            assert receipt["edits"] == ([[1024, 1]] if arm else [])
            if arm:
                detail = find(Path(str(audit) + ".paired"), result["id"])
                assert receipt["immediate"] == [True]
                assert detail["removed"] == 1023 and detail["retained"] == 1
                assert detail["first_hit"] == 0
                assert detail["second_hit"] == (length - 1) // 4096 * 4096, detail["second_hit"]
                answer = find(Path(str(audit) + ".answers"), detail["second_id"])
                assert not answer["retractions"]
                assert answer["enabled"] and answer["target"] == 156895 and not answer["edits"]
        print(f"prompt={length} control={arm} retained={len(text)} generated=1026", flush=True)

    with ThreadPoolExecutor(max_workers=slots) as pool:
        for arms, length in [((0, 1), 6203), ((1, 0), 6203), ((1,) * slots, 32640)]:
            jobs = [pool.submit(probe, arm, length) for arm in arms]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the integration checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, choices=(2, 4), default=2,
                        help="Expected concurrent requests (4 for the optimal launcher)")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument(
        "--audit", type=Path, help="Worker STEERING_AUDIT path for checking edit and cache receipts"
    )
    args = parser.parse_args()
    check(args.port, args.audit, args.slots)
