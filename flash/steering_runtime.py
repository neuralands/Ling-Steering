import hashlib
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from steering_settings import TARGETS, VERSION, cues_needed, selector
from chunk_gate import Chain, byte_table
from pondering import ENABLED as PONDERING, THRESHOLD
from chunk_overlap import BoundaryTransfer
from retention import COPY, REQUIRED, WINDOW, digest
from safetensors.torch import load

DETECTOR = "chunk128"
TP = 8
RANKS_PER_GATE = TP // 2
CHANNELS = 1280 // TP
PADDED = 256
WEIGHTS = "299a512db288ea52c8cc57166b0c36d8ba399c8a216b64c08b71bba538fa7b79"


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
    boundaries,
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
    boundary = ((tl.load(boundaries + s) >> (2 * (row % 4))) & 3) != 0
    available = tl.minimum(n, WINDOW)
    first = tile * 256
    if first >= available:
        return
    if not boundary:
        if (available < 1024) | (first + 256 < 512) | ((first + 1) * 2 > available):
            return
    copy_ok = boundary & (n >= COPY_START)
    ring = ring + s * RING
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
    boundaries,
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
    s = tl.load(slots + b).to(tl.int32)
    start = tl.load(table + s) if length > 1 else 0
    if (length <= 1) | (start < 1) | (length < start):
        for i in tl.static_range(4):
            tl.store(flags + b * 4 + i, 0)
        return
    target = tl.load(targets + s)
    base = length - start
    prev = (s * 8 + ((base - 1) & 7)) * 2
    closed = tl.load(state + prev, base > 0, 0)
    next_allowed = tl.load(state + prev + 1, base > 0, 0)
    chunk = tl.load(boundaries + s)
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
        mark = (chunk >> (2 * i)) & 3
        repeat = tl.where(peak >= 1024, 1,
                          tl.where(peak >= 512, 2, tl.where(cues >= REQUIRED, 3, 0)))
        reason = tl.where(n >= next_allowed, repeat, 0)
        edit = tl.where(closed == 0, tl.where((target == 1) & (mark == 2), 4, reason), 0)
        ponder = (closed == 0) & (target == 1) & (mark == 3) & (edit == 0) & (next_allowed == 0)
        edit = tl.where(ponder, 5, edit)
        streak = (((chunk >> (8 + i)) & 1) != 0) & (n >= 6144) & (mark != 0)
        streak = streak & (target == 1) & (closed == 0) & (edit == 0) & (next_allowed == 0)
        edit = tl.where(streak, 6, edit)
        next_allowed = tl.where(edit > 0, n + 64, next_allowed)
        pos = (s * 8 + ((n - 1) & 7)) * 2
        tl.store(state + pos, closed)
        tl.store(state + pos + 1, next_allowed)
        tl.store(flags + row, tl.where(edit > 0, target, 0))
        tl.store(events + s * 131072 + n - 1, edit, (n >= 1) & (n <= 131072))


class Tracker:
    def __init__(self, device):
        self.device = device
        self.events = torch.zeros((128, 131072), dtype=torch.int32, device=device)
        self.table = torch.zeros(128, dtype=torch.int32, device=device)
        self.targets = torch.zeros_like(self.table)
        self.boundaries = torch.zeros_like(self.table)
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

    def scan(self, slots, lens, ids):
        count = slots.numel()
        assert ids.numel() == 4 * count
        assert ids.is_contiguous() and slots.is_contiguous() and lens.is_contiguous()
        flags = torch.empty(4 * count, device=ids.device, dtype=torch.int32)
        parts = torch.empty((4 * count, self.tiles), device=ids.device, dtype=torch.int32)
        floor, copy, copy_start, cue_start, required = 1, COPY, 1, 1, REQUIRED
        _append[(count,)](self.table, slots, lens, ids, self.ring, self.capacity, num_warps=1)
        _evidence[(4 * count, self.tiles)](
            self.table,
            slots,
            lens,
            ids,
            self.ring,
            parts,
            self.boundaries,
            floor,
            copy,
            copy_start,
            cue_start,
            self.window,
            self.capacity,
            num_warps=4,
        )
        _decide[(count,)](
            self.table,
            slots,
            lens,
            ids,
            parts,
            self.boundaries,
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
    return {name: tensor.to(device) for name, tensor in load(data).items() if name in ("A", "B")}


class Runtime:
    def __init__(self, group):
        assert group.world_size == TP
        self.group = group
        self.rank = group.rank_in_group
        device = torch.device("cuda", torch.cuda.current_device())
        self.w = read_weights(device)
        assert all(t.device == device for t in self.w.values())
        self.a = self.w["A"].reshape(2, TP, CHANNELS)[:, self.rank].contiguous()
        self.flags = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.tracker = Tracker(device) if self.rank == 0 else None
        if self.rank == 0:
            self.pieces = byte_table(Path(os.environ["MODEL_DIR"]) / "tokenizer.json")
            self.chains = {}
            self.transfer = BoundaryTransfer(self.tracker.boundaries, self.chains, self.pieces)
        self.admissions = 0
        self.clean = False
        self.reported = set()
        print(
            f"Recheck {DETECTOR} TP8 rank {self.rank} weights={WEIGHTS}",
            flush=True,
        )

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
            need = None
            if ok and target == 1 and "thinking_history" in custom:
                need = cues_needed(custom["thinking_history"])
            self.chains[int(s)] = Chain(len(ids), target, need=need) if ok else None
            self.tracker.new(s, len(ids) if ok else 0, target)
            self.admissions += 1
            if self.admissions < 6:
                print(f"Recheck admission enabled={bool(ok)} prompt_length={len(ids)}", flush=True)

    def receipt(self, r):
        if self.rank or r.kv.req_pool_idx is None or getattr(r.multimodal_inputs, "mm_items", None):
            return
        out = list(r.output_ids_through_stop)
        s = int(r.kv.req_pool_idx)
        custom = r.sampling_params.custom_params or {}
        control = int(custom.get("recheck_control", 1))
        target = TARGETS[int(self.tracker.targets[s].item())]
        active = target is not None
        edits = []
        if active and len(out) > 1:
            ev = self.tracker.events[s, : len(out) - 1]
            nz = torch.nonzero(ev, as_tuple=False).squeeze(-1)
            if nz.numel():
                idxs = nz.tolist()
                vals = ev[nz].tolist()
                edits = [[int(i) + 1, int(v)] for i, v in zip(idxs, vals)]
        self.chains.pop(s, None)
        trace = {
            "rid": r.rid,
            "control": control,
            "thinking_history": custom.get("thinking_history"),
            "enabled": active,
            "seed": r.sampling_params.sampling_seed,
            "prompt": len(r.origin_input_ids),
            "prompt_hash": digest(r.origin_input_ids),
            "generated": len(out),
            "output_hash": digest(out),
            "edits": edits,
            "retractions": r.retraction_count,
            "profile": DETECTOR,
            "pondering_threshold": THRESHOLD if PONDERING else None,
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

        if self.rank or self.clean or not batch.reqs:
            return
        draft = batch.spec_info.draft_token.reshape(-1, 4)
        inputs = torch.cat((batch.req_pool_indices[:, None], batch.seq_lens[:, None], draft), dim=1)
        self.transfer.start(inputs)

    def observe(self, fb):
        if self.rank == 0:
            self.transfer.before_scan()
            self.flags = self.tracker.scan(fb.req_pool_indices, fb.seq_lens, fb.input_ids)

    def correct(self, x, y):
        n = x.shape[0]
        assert x.shape == (n, PADDED) and x.stride(1) == 1 and y.shape == (n, 4096)
        terms = pair_terms(x, self.a, self.rank, self.flags)
        terms = self.group.all_reduce(terms)
        pair_write(y, self.w["B"], terms, self.rank)


@triton.jit
def _pair_terms_kernel(
    x_ptr,
    a_ptr,
    flags_ptr,
    out_ptr,
    gate_idx: tl.constexpr,
    WRITE_FLAG: tl.constexpr,
    CHANNELS_C: tl.constexpr,
    PADDED_C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < CHANNELS_C
    xv = tl.load(x_ptr + row * PADDED_C + offs, mask=mask, other=0.0).to(tl.float32)
    a0 = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    a1 = tl.load(a_ptr + CHANNELS_C + offs, mask=mask, other=0.0).to(tl.float32)
    d0 = tl.sum(xv * a0, axis=0)
    d1 = tl.sum(xv * a1, axis=0)
    base = out_ptr + row * 8
    tl.store(base + 0, d0 if gate_idx == 0 else 0.0)
    tl.store(base + 1, d1 if gate_idx == 0 else 0.0)
    tl.store(base + 2, d0 if gate_idx == 1 else 0.0)
    tl.store(base + 3, d1 if gate_idx == 1 else 0.0)
    if WRITE_FLAG:
        tl.store(base + 4, tl.load(flags_ptr + row).to(tl.float32))
    else:
        tl.store(base + 4, 0.0)
    tl.store(base + 5, 0.0)
    tl.store(base + 6, 0.0)
    tl.store(base + 7, 0.0)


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


def pair_terms(x, a, rank, flags):
    n = x.shape[0]
    terms = torch.empty((n, 8), dtype=torch.float32, device=x.device)
    if n == 0:
        return terms
    if x.is_cuda and x.shape[1] == PADDED and x.stride(1) == 1 and a.is_contiguous():
        _pair_terms_kernel[(n,)](
            x,
            a,
            flags if rank == 0 else x,
            terms,
            gate_idx=rank // RANKS_PER_GATE,
            WRITE_FLAG=(rank == 0),
            CHANNELS_C=CHANNELS,
            PADDED_C=PADDED,
            BLOCK=256,
            num_warps=4,
        )
        return terms
    terms.zero_()
    offset = 2 * (rank // RANKS_PER_GATE)
    terms[:, offset : offset + 2] = (x[:, None, :CHANNELS].float() * a).sum(dim=-1)
    if rank == 0:
        terms[:, 4].copy_(flags)
    return terms


def pair_write(y, directions, terms, rank):
    if rank % RANKS_PER_GATE == 0:
        n = y.shape[0]
        if n == 0:
            return
        if y.is_cuda and y.is_contiguous() and directions.is_contiguous() and terms.is_contiguous():
            h = y.shape[1]
            _pair_write_kernel[(n, triton.cdiv(h, 1024))](
                y,
                directions,
                terms,
                gate_idx=rank // RANKS_PER_GATE,
                H=h,
                BLOCK=1024,
                num_warps=4,
            )
            return
        target = terms[:, 4].long()
        index = (target - 1).clamp_min(0)
        dot = terms.gather(1, (index + 2 * (rank // RANKS_PER_GATE))[:, None])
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
