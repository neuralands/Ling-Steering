import os
import random

import steering_runtime as rc
from pondering_checks import check_pondering
import torch


def step(history, token, n, accepted_after, bounds, size, floor, copy, start, cue_start, required):
    if token in (156904, 156896, 156892, 156895):
        return 0, float("inf")
    if n < max(floor, accepted_after):
        return 0, accepted_after
    window = history[-min(n, size) :]
    direct = any(window[-d:] == window[-2 * d : -d] for d in range(512, len(window) // 2 + 1))
    reason = int(direct)
    if not direct and bounds:
        cue = n >= cue_start and window.count(chr(53378)) >= required
        match = n >= start and window[-copy:] in window[:-copy]
        reason = 2 if match else 3 if cue else 0
    return reason, n + 64 if reason else accepted_after


def verify(device):
    w = rc.read_weights(device)
    tracker = rc.Tracker(device)
    size = 12288
    profile = rc.DETECTOR
    spec = (1, 192, 1, 1, 128)
    floor, copy, copy_start, cue_start, required = spec
    assert tracker.window == size
    floor = max(floor, 2 * 512)
    copy_start = max(copy_start, 2 * copy)
    cue_start = max(cue_start, required + 1)
    flags = [True, True, False]
    slot = torch.tensor([5, 3], dtype=torch.int64, device=device)
    lens = torch.tensor([1, 1], dtype=torch.int32, device=device)
    ids = torch.zeros(8, dtype=torch.int64, device=device)
    graph = None
    if device == "cuda":
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                tracker.scan(slot, lens, ids)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = tracker.scan(slot, lens, ids)

    rng = random.Random(617)

    def fresh(count=size):
        return [rng.randrange(500, 50000) for _ in range(count)]

    def prime(history, seen, s=5, prompt=21):
        tracker.new(s, prompt)
        tracker.state[s].zero_()
        indices = torch.arange(seen - len(history), seen, device=device) % tracker.capacity
        tracker.ring[s, indices] = torch.tensor(history, device=device, dtype=torch.int32)

    tests = 0

    def check(history, seen, batches, forced=None):
        nonlocal tests
        prime(history, seen)
        accepted_after = 0
        history = "".join(map(chr, history))
        for tokens, columns, count in batches:
            lens[0] = 21 + seen
            ids[:4] = torch.tensor(tokens, device=device)
            tracker.boundaries[5] = sum(int(flags[c]) << (2*i) for i,c in enumerate(columns))
            if graph:
                graph.replay()
                edits = captured.tolist()
            else:
                edits = tracker.scan(slot, lens, ids).tolist()
            assert edits[4:] == [0] * 4, edits
            want = []
            provisional, after = history, accepted_after
            for i, (t, c) in enumerate(zip(tokens, columns)):
                provisional = (provisional + chr(t))[-size:]
                action, after = step(provisional, t, seen + i + 1, after, flags[c], size, *spec)
                want.append(action)
                if i + 1 == count:
                    history, accepted_after = provisional, after
            assert edits[:4] == [int(bool(e)) for e in want], (profile, seen, tokens, edits, want)
            assert tracker.events[5, seen : seen + 4].tolist() == want
            if forced is not None:
                assert want[0] == forced, (want, forced)
            seen += count
            tests += 1

    ns = [2] * 4
    check(
        [15] * min(size, floor - 2),
        floor - 2,
        [([15] * 4, ns, 1), ([15, 156904, 71, 72], ns, 1)] + [([15] * 4, ns, 4)] * 17,
    )
    for marker in (156904, 156896, 156892, 156895):
        prefix = fresh(size - required) + [53378] * required
        check(
            prefix,
            cue_start - 1,
            [([marker, 13, 71, 72], [2, 0, 2, 2], 4), ([198, 73, 74, 75], [1, 2, 2, 2], 2)],
            0,
        )
    for gap in [9, 511, 512, 513, 769, 1024, 2047, 3072, 3073, 4097, 6144, 6145]:
        block = fresh(gap)
        seq = (block * (2 + size // gap))[-size:]
        check([559] + seq[:-1], 24575, [([seq[-1], 72, 73, 74], ns, 4)], int(2 * gap <= size))
        if 512 <= gap <= size // 2:
            seq[-gap - 11] += 1
            check([559] + seq[:-1], 24575, [([seq[-1], 72, 73, 74], ns, 4)], 0)
    for col, t in enumerate([271, 198]):
        for num in [required - 1, required]:
            prefix = fresh(min(cue_start - 1, size) - num) + [53378] * num
            check(
                prefix,
                cue_start - 1,
                [([t, 73, t, 15], [col, 2, col, 2], 3)],
                3 if num == required else 0,
            )
            check(prefix, cue_start - 1, [([t, 73, t, 15], [2, 2, col, 2], 2)], 0)
        suffix = fresh(copy - 1) + [t]
        for n in [copy_start - 1, copy_start, 24576, 24577]:
            seq = suffix + fresh(min(n, size) - 2 * copy) + suffix
            check(
                [555] + seq[:-1],
                n - 1,
                [([t, 71, 72, 73], [col, 2, 2, 2], 1)],
                2 if n >= copy_start else 0,
            )
        check(seq[:-1] + [77], copy_start - 1, [([t, 71, 72, 73], [col, 2, 2, 2], 4)], 0)
        q = [53378] * required
        for extra in (0, 1):
            history = q + fresh(size - 1 - required + extra)
            check(history, 17000, [([t, 71, 72, 73], [col, 2, 2, 2], 1)], 0 if extra else 3)
        stale = q + suffix + fresh(floor - copy - 1) + suffix[:-1]
        check(stale, floor - 1, [([t, 71, 72, 73], [col, 2, 2, 2], 4)], 0)
        check(
            q + fresh(cue_start - 1 - required),
            cue_start - 1,
            [([t, 71, 72, 73], [col, 2, 2, 2], 1)],
            3,
        )
        check(
            prefix,
            cue_start - 1,
            [
                ([71, t, 156904, 198], [2, col, 2, 1], 1),
                ([72, 156896, t, 15], [2, 2, col, 2], 1),
                ([t, 71, 72, 73], [col, 2, 2, 2], 4),
            ],
        )
    check([15] * min(size, floor - 1), floor - 1, [([156904] * 4, ns, 4)])
    check([], 0, [([15] * 4, ns, 4)], 0)
    prime([15] * min(size, floor - 1), floor - 1, s=3)
    tracker.new(5, 0)
    lens.fill_(21 + floor - 1)
    ids.fill_(15)
    if graph:
        graph.replay()
        out = captured
    else:
        out = tracker.scan(slot, lens, ids)
    assert out.tolist() == [0] * 4 + [1, 0, 0, 0]

    def replay():
        if graph:
            graph.replay()
            return captured.tolist()
        return tracker.scan(slot, lens, ids).tolist()

    for first, second in ((2, 1), (1, 2), (2, 2), (0, 2)):
        for s, code in ((5, first), (3, second)):
            tracker.new(s, 21 if code else 0, code)
            tracker.ring[s, :1023].fill_(15)
            for offset in (0, 512):
                tracker.ring[s, offset:offset + required].fill_(53378)
            tracker.state[s].zero_()
        ids.fill_(15)
        lens.fill_(21 + 1023)
        ids[0] = 156896
        assert replay() == [0] * 4 + [second, 0, 0, 0]
        ids.fill_(15)
        assert replay() == [first, 0, 0, 0, second, 0, 0, 0]
        ids.fill_(156896)
        lens.fill_(21 + 1024)
        assert replay() == [0] * 8
        ids.fill_(13)
        tracker.boundaries.fill_(85)
        for i in range(0, 68, 4):
            lens.fill_(21 + 1025 + i)
            assert replay() == [0] * 8
        tracker.state[:, :, 0].zero_()
        assert replay() == [first, 0, 0, 0, second, 0, 0, 0]
    for i in range(4):
        for slot_id, target in [(5,1), (3,2)]:
            tracker.new(slot_id,21,target)
            tracker.boundaries[slot_id] = 2 << (2*i)
        lens.fill_(21)
        ids.fill_(271)
        assert replay() == [int(j == i) for j in range(8)]
        assert tracker.events[5,i].item() == 4
    check_pondering(tracker, prime, replay, lens, ids)
    print("Mixed slot targets, rejected drafts and tool-argument protection passed", flush=True)
    print(profile, tests, "four-position checks, mixed controls and slot reuse passed", flush=True)
    return w


def check_writeback(device, w):
    torch.manual_seed(56)
    for n in (4, 8, 12, 16, 20, 24, 28, 32, 48, 64):
        for scale in (0.05, 1.0, 8.0):
            x = (torch.randn(n, 1280, device=device) * scale).bfloat16()
            flags = torch.arange(n, device=device, dtype=torch.int32) % 3
            pad = rc.PADDED - rc.CHANNELS
            chunks = [torch.nn.functional.pad(a, (0, pad), value=900.0) for a in x.chunk(rc.TP, 1)]
            slices = w["A"].reshape(2, rc.TP, rc.CHANNELS)
            ts = sum(rc.pair_terms(chunks[i], slices[:, i], i, flags if i == 0 else None)
                     for i in range(rc.TP))
            assert torch.equal(ts[:, 4], flags)
            reference = (x.float().reshape(n, 1, 2, 640) * w["A"]).sum(-1)
            torch.testing.assert_close(
                ts[:, :4], reference.transpose(1, 2).reshape(n, 4), atol=3e-5, rtol=2e-5
            )
            expect = torch.zeros((n, 4096), device=device)
            for k in (1, 2):
                mask = flags == k
                expect[mask] = (0.5 * (1 + reference[mask, k - 1].tanh())).sum(1)[:, None] * w["B"][
                    k - 1
                ]
            ys = [torch.zeros((n, 4096), dtype=torch.float32, device=device) for _ in range(rc.TP)]
            for i in range(rc.TP):
                rc.pair_write(ys[i], w["B"], ts, i)
                y = torch.randn(n, 4096, device=device, dtype=torch.bfloat16)
                orig = y.clone()
                rc.pair_write(y, w["B"], ts, i)
                assert torch.equal(y, (orig.float() + ys[i]).bfloat16())
                assert torch.equal(y[flags == 0], orig[flags == 0])
            torch.testing.assert_close(sum(ys), expect, atol=3e-5, rtol=2e-5)
    print(
        "Both TP8 gates agreed with two logical TP2 gates; padded channels ignored; disabled rows identical",
        device,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the controller self-test")
    torch.manual_seed(9175)
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
    check_writeback(device, verify(device))
