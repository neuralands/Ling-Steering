import os
import random

import steering_runtime as rc
import torch


def step(history, token, n, accepted_after, bounds, size, floor, copy, start, cue_start, required):
    if token in (156904, 156896, 156892, 156895):
        return 0, float("inf")
    if n < max(floor, accepted_after):
        return 0, accepted_after
    window = history[-min(n, size) :]
    direct = any(window[-d:] == window[-2 * d : -d] for d in range(512, len(window) // 2 + 1))
    reason = int(direct)
    if not direct and token in (13, 198):
        cue = n >= cue_start and window.count(chr(53378)) >= required
        match = n >= start and window[-copy:] in window[:-copy]
        col = int(token == 198)
        if (cue or match) and bounds[col]:
            reason = 2 + col
    return reason, n + 64 if reason else accepted_after


def verify(device, w):
    tracker = rc.Tracker(w, device)
    size = 12288
    profile = "air_tp4"
    spec = (1, 192, 1, 1, 9)
    floor, copy, copy_start, cue_start, required = spec
    assert tracker.window == size
    floor = max(floor, 2 * 512)
    copy_start = max(copy_start, 2 * copy)
    cue_start = max(cue_start, required + 1)
    targets = torch.tensor([[6.0, -6.0], [-6.0, 6.0], [-6.0, -6.0]])
    x = (
        ((targets + w["cutoff"].cpu() - w["bias"].cpu()) @ torch.linalg.pinv(w["weight"].cpu()))
        .bfloat16()
        .to(device)
    )
    flags = (x.float() @ w["weight"] + w["bias"] >= w["cutoff"]).tolist()
    assert flags == [[True, False], [False, True], [False, False]]
    slot = torch.tensor([5, 3], dtype=torch.int64, device=device)
    lens = torch.tensor([1, 1], dtype=torch.int32, device=device)
    ids = torch.zeros(8, dtype=torch.int64, device=device)
    hidden = torch.empty(8, 2560, dtype=torch.bfloat16, device=device)
    hidden.zero_()
    graph = None
    if device == "cuda":
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                tracker.scan(slot, lens, ids, hidden)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = tracker.scan(slot, lens, ids, hidden)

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
            hidden[:4] = x[columns]
            if graph:
                graph.replay()
                edits = captured.tolist()
            else:
                edits = tracker.scan(slot, lens, ids, hidden).tolist()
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
    for col, t in enumerate([13, 198]):
        for num in [required - 1, required]:
            prefix = fresh(min(cue_start - 1, size) - num) + [53378] * num
            check(
                prefix,
                cue_start - 1,
                [([t, 73, t, 15], [col, 2, col, 2], 3)],
                (2 + col) if num == required else 0,
            )
            check(prefix, cue_start - 1, [([t, 73, t, 15], [1 - col, 2, col, 2], 2)], 0)
        suffix = fresh(copy - 1) + [t]
        for n in [copy_start - 1, copy_start, 24576, 24577]:
            seq = suffix + fresh(min(n, size) - 2 * copy) + suffix
            check(
                [555] + seq[:-1],
                n - 1,
                [([t, 71, 72, 73], [col, 2, 2, 2], 1)],
                (2 + col) if n >= copy_start else 0,
            )
        check(seq[:-1] + [77], copy_start - 1, [([t, 71, 72, 73], [col, 2, 2, 2], 4)], 0)
        q = [53378] * required
        for extra in (0, 1):
            history = q + fresh(size - 1 - required + extra)
            check(history, 17000, [([t, 71, 72, 73], [col, 2, 2, 2], 1)], 0 if extra else 2 + col)
        stale = q + suffix + fresh(floor - copy - 1) + suffix[:-1]
        check(stale, floor - 1, [([t, 71, 72, 73], [col, 2, 2, 2], 4)], 0)
        check(
            q + fresh(cue_start - 1 - required),
            cue_start - 1,
            [([t, 71, 72, 73], [col, 2, 2, 2], 1)],
            2 + col,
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
        out = tracker.scan(slot, lens, ids, hidden)
    assert out.tolist() == [0] * 4 + [1, 0, 0, 0]

    def replay():
        if graph:
            graph.replay()
            return captured.tolist()
        return tracker.scan(slot, lens, ids, hidden).tolist()

    for first, second in ((2, 1), (1, 2), (2, 2), (0, 2)):
        for s, code in ((5, first), (3, second)):
            tracker.new(s, 21 if code else 0, code)
            tracker.ring[s, :1023].fill_(15)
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
        ids.fill_(15)
        for i in range(70):
            lens.fill_(21 + 1025 + i)
            assert replay() == [0] * 8
    print("Mixed slot targets, rejected drafts and tool-argument protection passed", flush=True)
    print(profile, tests, "four-position checks, mixed controls and slot reuse passed", flush=True)


def check_writeback(device, w):
    torch.manual_seed(56)
    for n in (4, 8, 12, 16, 20, 24, 28, 32):
        for scale in (0.05, 1.0, 8.0):
            x = (torch.randn(n, 768, device=device) * scale).bfloat16()
            flags = torch.arange(n, device=device, dtype=torch.int32) % 3
            chunks = [torch.nn.functional.pad(a, (0, 64), value=900.0) for a in x.chunk(4, 1)]
            slices = w["A"].reshape(2, 4, 192)
            ts = sum(rc.pair_terms(chunks[i], slices[:, i], i, flags) for i in range(4))
            reference = (x.float().reshape(n, 1, 2, 384) * w["A"]).sum(-1)
            torch.testing.assert_close(
                ts[:, :4], reference.transpose(1, 2).reshape(n, 4), atol=3e-5, rtol=2e-5
            )
            expect = torch.zeros((n, 2560), device=device)
            for k in (1, 2):
                mask = flags == k
                expect[mask] = (0.5 * (1 + reference[mask, k - 1].tanh())).sum(1)[:, None] * w["B"][
                    k - 1
                ]
            ys = [torch.zeros((n, 2560), dtype=torch.float32, device=device) for _ in range(4)]
            for i in range(4):
                rc.pair_write(ys[i], w["B"], ts, i)
                y = torch.randn(n, 2560, device=device, dtype=torch.bfloat16)
                orig = y.clone()
                rc.pair_write(y, w["B"], ts, i)
                assert torch.equal(y, (orig.float() + ys[i]).bfloat16())
                assert torch.equal(y[flags == 0], orig[flags == 0])
            torch.testing.assert_close(sum(ys), expect, atol=3e-5, rtol=2e-5)
    print(
        "Both TP4 gates agreed with two logical TP2 gates; padded channels ignored; disabled rows identical",
        device,
    )


def check_routed_fp8():
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
    for n in (8, 32, 256, 4096):
        for size in (0.0, 0.00001, 1.0, 8.0, 256.0):
            x = torch.randn((n, 512), device="cuda", dtype=torch.bfloat16) * size
            x[0, :256] = 32
            x[0, 256:] = 14
            gate, up = x.chunk(2, dim=-1)
            expected = sglang_per_token_group_quant_fp8(
                torch.nn.functional.silu(gate) * up, 128, scale_ue8m0=True
            )
            actual = rc.routed_swiglu_fp8(x)
            assert torch.equal(expected[1], actual[1]), (n, size, expected[1][1], actual[1][1])
            assert torch.equal(expected[0].view(torch.uint8), actual[0].view(torch.uint8)), (
                n, size, (expected[0].view(torch.uint8) != actual[0].view(torch.uint8)).sum()
            )
    print("Air TP4 routed BF16 / FP8 bytes and scales match", flush=True)


def check_shared_swiglu():
    import torch.nn.functional as F
    vals = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(torch.bfloat16)
    gates = vals[torch.isfinite(vals)]
    x = torch.randn((512, 512), dtype=torch.bfloat16, device="cuda") * 6
    raw = x[:, :192].contiguous()
    raw.flatten()[:gates.numel()] = gates
    x[:, :192] = raw
    for limit in (None, 5, 7):
        for batch in (4, 32, 512):
            data = x[:batch]
            a, b = F.silu(data[:, :192]), data[:, 256:448]
            if limit:
                a, b = a.clamp(max=limit), b.clamp(min=-limit, max=limit)
            expected = F.pad(a * b, (0, 64))
            actual = rc.shared_swiglu(data, limit)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print("Air TP4 shared SwiGLU passed all finite BF16 gate values and limits", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the controller self-test")
    torch.manual_seed(9175)
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
    weights = rc.read_weights(device)
    verify(device, weights)
    check_writeback(device, weights)
    if device == "cuda":
        check_shared_swiglu()
        check_routed_fp8()
