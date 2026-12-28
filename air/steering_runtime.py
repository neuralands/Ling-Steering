import hashlib
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from steering_settings import TARGETS, VERSION, selector
from retention import COPY, REQUIRED, WINDOW, digest
from safetensors.torch import load

DETECTOR = "air_tp4"
WEIGHTS = "d48ba4242fd5cf092a614d0fa222d20de768102a85cfd8aa104b083a1d8f79b4"


@triton.jit
def _append(table, slots, lens, ids, ring, RING: tl.constexpr):
    b = tl.program_id(0)
    s = tl.load(slots + b).to(tl.int32)
    length = tl.load(lens + b).to(tl.int32)
    if length <= 1:
        return
    start = tl.load(table + s)
    if (start < 1) | (length < start):
        return
    i = tl.arange(0, 4)
    tl.store(ring + s * RING + ((length - start + i) & (RING - 1)), tl.load(ids + b * 4 + i))


@triton.jit
def _evidence(
    table,
    slots,
    lens,
    ids,
    ring,
    parts,
    FLOOR: tl.constexpr,
    COPY: tl.constexpr,
    COPY_START: tl.constexpr,
    CUE_START: tl.constexpr,
    WINDOW: tl.constexpr,
    RING: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    b = row // 4
    out = parts + row * (WINDOW // 256) + tile
    tl.store(out, 0)
    length = tl.load(lens + b).to(tl.int32)
    if length <= 1:
        return
    s = tl.load(slots + b).to(tl.int32)
    start = tl.load(table + s)
    n = length - start + (row % 4) + 1
    if (start < 1) | (n < FLOOR):
        return
    token = tl.load(ids + row).to(tl.int32)
    boundary = (token == 13) | (token == 198)
    copy_ok = boundary & (n >= COPY_START)
    if (tile >= WINDOW // 512) & ~boundary:
        return
    ring = ring + s * RING
    available = tl.minimum(n, WINDOW)
    end = n - 1
    j = tile * 256 + tl.arange(0, 256)
    cues = tl.full((), 0, tl.int32)
    if boundary & (n >= CUE_START):
        cues = tl.sum(
            (tl.load(ring + ((end - j) & (RING - 1)), j < available, 0) == 53378).to(tl.int32), 0
        )

    gap = j + 1
    direct = (gap >= 512) & (gap * 2 <= available)
    copy = copy_ok & (gap >= COPY) & (gap + COPY <= available)
    possible = (direct | copy) & (tl.load(ring + ((end - gap) & (RING - 1))) == token)
    for k in tl.static_range(1, 4):
        offset = (COPY - 1) * k // 3
        possible = possible & (
            tl.load(ring + ((end - gap - offset) & (RING - 1)))
            == tl.load(ring + ((end - offset) & (RING - 1)))
        )
    d = tl.min(tl.where(possible, gap, RING), 0)
    copied = tl.full((), 0, tl.int32)
    cycle = tl.full((), 0, tl.int32)
    while d < RING:
        idx = tl.arange(0, RING // 2)
        adjacent = (d >= 512) & (d * 2 <= available)
        limit = tl.where(adjacent, d, COPY)
        a = tl.load(ring + ((end - idx) & (RING - 1)), idx < limit, 0)
        z = tl.load(ring + ((end - d - idx) & (RING - 1)), idx < limit, 0)
        first_bad = tl.min(tl.where(a != z, idx, RING // 2), 0)
        cycle = (adjacent & (first_bad >= d)).to(tl.int32)
        copied = copied | (copy_ok & (first_bad >= COPY)).to(tl.int32)
        possible = possible & (gap > d) & (cycle == 0) & (direct | (copied == 0))
        d = tl.min(tl.where(possible, gap, RING), 0)
    tl.store(out, cues | (copied << 9) | (cycle << 10))


@triton.jit
def _decide(
    table,
    slots,
    lens,
    ids,
    parts,
    logits,
    bias,
    cutoff,
    state,
    flags,
    targets,
    events,
    REQUIRED: tl.constexpr,
    TILES: tl.constexpr,
    REDUCTION: tl.constexpr,
):
    b = tl.program_id(0)
    length = tl.load(lens + b).to(tl.int32)
    if length <= 1:
        return
    s = tl.load(slots + b).to(tl.int32)
    start = tl.load(table + s)
    if (start < 1) | (length < start):
        return
    target = tl.load(targets + s)
    base = length - start
    prev = (s * 8 + ((base - 1) & 7)) * 2
    closed = tl.load(state + prev, base > 0, 0)
    next_allowed = tl.load(state + prev + 1, base > 0, 0)
    j = tl.arange(0, REDUCTION)
    for i in tl.static_range(4):
        row = b * 4 + i
        n = base + i + 1
        token = tl.load(ids + row).to(tl.int32)
        closed = closed | (
            ((target == 1) & (token == 156904))
            | (token == 156896)
            | (token == 156892)
            | (token == 156895)
        ).to(tl.int32)
        evidence = tl.load(parts + row * TILES + j, j < TILES, 0)
        peak = tl.max(evidence, 0)
        cues = tl.sum(evidence & 511, 0)
        col = (token == 198).to(tl.int32)
        passed = tl.load(logits + row * 2 + col) + tl.load(bias + col) >= tl.load(cutoff + col)
        gate = ((token == 13) | (token == 198)) & ((peak >= 512) | (cues >= REQUIRED))
        reason = tl.where(peak >= 1024, 1, tl.where(gate & passed, 2 + col, 0))
        edit = tl.where((closed == 0) & (n >= next_allowed), reason, 0)
        next_allowed = tl.where(edit > 0, n + 64, next_allowed)
        pos = (s * 8 + ((n - 1) & 7)) * 2
        tl.store(state + pos, closed)
        tl.store(state + pos + 1, next_allowed)
        tl.store(flags + row, tl.where(edit > 0, target, 0))
        tl.store(events + s * 131072 + n - 1, edit, (n >= 1) & (n <= 131072))


class Tracker:
    def __init__(self, w, device):
        self.w = w
        self.events = torch.zeros((128, 131072), dtype=torch.int32, device=device)
        self.table = torch.zeros(128, dtype=torch.int32, device=device)
        self.targets = torch.zeros_like(self.table)
        self.state = torch.zeros((128, 8, 2), dtype=torch.int32, device=device)
        self.window = WINDOW
        self.capacity = triton.next_power_of_2(self.window + 3)
        self.tiles = self.window // 256
        self.ring = torch.zeros((128, self.capacity), dtype=torch.int32, device=device)

    def new(self, s, start, target=1):
        assert 0 <= s < len(self.table)
        assert not start or target in (1, 2)
        self.table[s].fill_(start)
        self.targets[s].fill_(target if start else 0)
        self.events[s].zero_()

    def scan(self, slots, lens, ids, x):
        count = slots.numel()
        assert x.shape == (4 * count, 2560) and ids.numel() == x.shape[0]
        assert ids.is_contiguous() and slots.is_contiguous() and lens.is_contiguous()
        flags = torch.zeros(x.shape[0], device=x.device, dtype=torch.int32)
        parts = torch.empty((x.shape[0], self.tiles), device=x.device, dtype=torch.int32)
        floor, copy, copy_start, cue_start, required = 1, COPY, 1, 1, REQUIRED
        _append[(count,)](self.table, slots, lens, ids, self.ring, self.capacity, num_warps=1)
        _evidence[(4 * count, self.tiles)](
            self.table,
            slots,
            lens,
            ids,
            self.ring,
            parts,
            floor,
            copy,
            copy_start,
            cue_start,
            self.window,
            self.capacity,
            num_warps=4,
        )
        logits = x.float() @ self.w["weight"]
        _decide[(count,)](
            self.table,
            slots,
            lens,
            ids,
            parts,
            logits,
            self.w["bias"],
            self.w["cutoff"],
            self.state,
            flags,
            self.targets,
            self.events,
            required,
            self.tiles,
            triton.next_power_of_2(self.tiles),
            num_warps=1,
        )
        return flags


def read_weights(device="cuda"):
    data = Path(__file__).with_name("steering.safetensors").read_bytes()
    if hashlib.sha256(data).hexdigest() != WEIGHTS:
        raise RuntimeError("Steering weight mismatch")
    return {name: tensor.to(device) for name, tensor in load(data).items()}


class Runtime:
    def __init__(self, group):
        assert group.world_size == 4
        self.group = group
        self.rank = group.rank_in_group
        device = torch.device("cuda", torch.cuda.current_device())
        self.w = read_weights(device)
        assert all(t.device == device for t in self.w.values())
        self.a = self.w["A"].reshape(2, 4, 192)[:, self.rank].contiguous()
        self.flags = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.tracker = Tracker(self.w, "cuda") if self.rank == 0 else None
        self.clean = False
        self.reported = set()
        print(f"Steering TP4 rank {self.rank} weights={WEIGHTS}", flush=True)

    def admit(self, batch):
        if self.rank:
            return
        for r in batch.reqs:
            s = r.kv.req_pool_idx
            ids = r.origin_input_ids
            custom = r.sampling_params.custom_params or {}
            target = selector(custom)
            expected = 156904 if custom.get("_steering_phase") == "answer" else 156903
            ok = (
                target != 0
                and len(ids) > 0
                and ids[-1] == expected
                and not getattr(r.multimodal_inputs, "mm_items", None)
                and r.input_embeds is None
                and not r.retraction_count
            )
            self.tracker.new(s, len(ids) if ok else 0, target)

    def receipt(self, r):
        if self.rank or r.kv.req_pool_idx is None:
            return
        out = list(r.output_ids_through_stop)
        s = int(r.kv.req_pool_idx)
        custom = r.sampling_params.custom_params or {}
        control = int(custom.get("recheck_control", 1))
        target = TARGETS[int(self.tracker.targets[s].item())]
        active = target is not None
        edits = []
        if active and len(out) > 1:
            vals = self.tracker.events[s, : len(out) - 1].tolist()
            edits = [[i + 1, v] for i, v in enumerate(vals) if v]
        trace = {
            "rid": r.rid,
            "control": control,
            "enabled": active,
            "seed": r.sampling_params.sampling_seed,
            "prompt": len(r.origin_input_ids),
            "prompt_hash": digest(r.origin_input_ids),
            "generated": len(out),
            "output_hash": digest(out),
            "edits": edits,
            "retractions": r.retraction_count,
            "profile": DETECTOR,
            "pipeline": "steering",
            "steering_version": VERSION,
            "target": target,
            "immediate": [out[i] == target for i, _ in edits],
            "phase": custom.get("_steering_phase"),
        }
        log = os.environ["STEERING_AUDIT"] + (".answers" if trace["phase"] == "answer" else "")
        with open(log, "a") as f:
            f.write(json.dumps(trace) + "\n")

    def verify(self, batch, topk, width):
        if topk != 1 or width != 4:
            raise RuntimeError("Recheck needs a linear NEXTN verification of width 4")
        self.clean = bool(batch.reqs) and all(
            (r.sampling_params.custom_params or {}).get("recheck_control", 1) in (0, "0")
            for r in batch.reqs
        )

    def observe(self, x, fb):
        if self.rank == 0:
            self.flags = self.tracker.scan(fb.req_pool_indices, fb.seq_lens, fb.input_ids, x)

    def correct(self, x, y):
        n = x.shape[0]
        assert x.shape == (n, 256) and x.stride(1) == 1 and y.shape == (n, 2560)
        terms = pair_terms(x, self.a, self.rank, self.flags)
        terms = self.group.all_reduce(terms)
        pair_write(y, self.w["B"], terms, self.rank)


def pair_terms(x, a, rank, flags):
    terms = torch.zeros((x.shape[0], 8), dtype=torch.float32, device=x.device)
    offset = 2 * (rank // 2)
    terms[:, offset : offset + 2] = (x[:, None, :192].float() * a).sum(dim=-1)
    if rank == 0:
        terms[:, 4].copy_(flags)
    return terms


@triton.jit
def _routed_swiglu_fp8(inp, out, scales, K: tl.constexpr):
    group = tl.program_id(0)
    row = group // (K // 128)
    cols = (group % (K // 128)) * 128 + tl.arange(0, 128)
    base = row * (2 * K) + cols
    gate = tl.load(inp + base).to(tl.float32)
    up = tl.load(inp + base + K).to(tl.float32)
    act = tl.div_rn(gate, 1.0 + tl.extra.cuda.libdevice.exp(-gate))
    act = act.to(tl.bfloat16).to(tl.float32)
    prod = (act * up).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(prod), 0), 1e-10)
    scale = tl.div_rn(amax, 448.0)
    bits = scale.to(tl.uint32, bitcast=True)
    scale = ((bits + 0x007FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
    quant = tl.clamp(prod / scale, -448.0, 448.0)
    tl.store(out + row * K + cols, quant.to(out.dtype.element_ty))
    tl.store(scales + group, scale)


def routed_swiglu_fp8(x):
    n, k = x.shape[0], x.shape[1] // 2
    out = x.new_empty((n, k), dtype=torch.float8_e4m3fn)
    scales = x.new_empty((n, k // 128), dtype=torch.float32)
    _routed_swiglu_fp8[(n * (k // 128),)](x, out, scales, K=k, num_warps=1)
    return out, scales


@triton.jit
def _air_shared_swiglu(inp, out, LIMIT: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 256)
    gate = tl.load(inp + row * 512 + col, mask=col < 192, other=0).to(tl.float32)
    up = tl.load(inp + row * 512 + 256 + col, mask=col < 192, other=0).to(tl.float32)
    act = tl.div_rn(gate, 1.0 + tl.extra.cuda.libdevice.exp(-gate))
    act = act.to(tl.bfloat16).to(tl.float32)
    if LIMIT:
        act = tl.minimum(act, LIMIT)
        up = tl.maximum(-LIMIT, tl.minimum(up, LIMIT))
    tl.store(out + row * 256 + col, act * up)


def shared_swiglu(x, limit):
    out = x.new_empty((x.shape[0], 256))
    _air_shared_swiglu[(x.shape[0],)](x, out, LIMIT=limit or 0, num_warps=4)
    return out


@triton.jit
def _pair_write_kernel(
    y_ptr,
    b_ptr,
    terms_ptr,
    gate_idx: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    target = tl.load(terms_ptr + row * 8 + 4).to(tl.int32)
    if target <= 0:
        return
    index = target - 1
    dot = tl.load(terms_ptr + row * 8 + gate_idx * 2 + index)
    gate = 0.5 * (1.0 + tl.extra.cuda.libdevice.tanh(dot))
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < H
    yv = tl.load(y_ptr + row * H + col, mask=mask, other=0.0).to(tl.float32)
    bv = tl.load(b_ptr + index * H + col, mask=mask, other=0.0).to(tl.float32)
    gate_vec = tl.full([BLOCK], 0.0, dtype=tl.float32) + gate
    delta = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=f,f,f", [gate_vec, bv], dtype=tl.float32, is_pure=True, pack=1
    )
    out_val = tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=f,f,f", [yv, delta], dtype=tl.float32, is_pure=True, pack=1
    )
    tl.store(y_ptr + row * H + col, out_val.to(y_ptr.dtype.element_ty), mask=mask)


def pair_write(y, directions, terms, rank):
    if rank % 2 == 0:
        if (
            y.is_cuda and y.dtype == torch.bfloat16 and y.is_contiguous()
            and directions.is_contiguous() and terms.is_contiguous()
            and y.shape[0] and y.shape[1] == 2560
        ):
            _pair_write_kernel[(y.shape[0], triton.cdiv(2560, 1024))](
                y, directions, terms, gate_idx=rank // 2, H=2560, BLOCK=1024, num_warps=4
            )
            return
        target = terms[:, 4].long()
        index = (target - 1).clamp_min(0)
        dot = terms.gather(1, (index + 2 * (rank // 2))[:, None])
        gate = 0.5 * (1 + dot.tanh())
        updated = (y.float() + gate * directions.index_select(0, index)).to(y.dtype)
        y.copy_(torch.where((target > 0)[:, None], updated, y))


capture_reference = False
runtime = None


def install():
    global runtime
    if runtime is None:
        from sglang.srt.distributed.parallel_state import get_tp_group

        runtime = Runtime(get_tp_group())
