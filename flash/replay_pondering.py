import json
import os
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import steering_runtime as rc
from chunk_gate import byte_table
from chunk_overlap import BoundaryTransfer
from pondering import ENABLED, WIDTH
from retention import CLOSE


def fixture(pieces):
    ids = {b: t for t, b in pieces.items()}
    words = [ids[b" " + w] for w in b"red blue green yellow black white orange purple".split()]
    tokens = random.Random(512).choices(words, k=32 * WIDTH)
    for n in range(0, len(tokens), WIDTH):
        tokens[n] = ids[b" Maybe"]
        tokens[n + 1:n + 3] = [ids[b"\n"]] * 2
    gap = tokens.copy()
    gap[WIDTH] = words[0]
    return tokens, gap


def request(slot, phase="thinking", enabled=1):
    params = {"recheck_control": enabled, "_steering_phase": phase}
    return NS(rid=str(slot), kv=NS(req_pool_idx=slot), retraction_count=0,
              origin_input_ids=[23, CLOSE if phase == "answer" else 156903],
              sampling_params=NS(custom_params=params, sampling_seed=None),
              multimodal_inputs=None, input_embeds=None)


def replay(pieces, count, overlap):
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        BreakableCUDAGraph,
    )

    tracker = rc.Tracker("cuda")
    rt = rc.Runtime.__new__(rc.Runtime)
    rt.lane = int(rc.TP == 16 and count == 4)
    rt.rank = 8 * rt.lane
    rt.chains, rt.tracker, rt.admissions = {}, tracker, 0
    rt.transfer = BoundaryTransfer(tracker.boundaries, rt.chains, pieces)
    reqs = [request(7), request(12, enabled=0), request(1, "answer"), request(4)][:count]
    width = 4 * count
    batch = NS(reqs=reqs, req_pool_indices=torch.tensor([r.kv.req_pool_idx for r in reqs], device="cuda"),
               seq_lens=torch.full((count,), 2, dtype=torch.int32, device="cuda"),
               input_ids=torch.zeros(width, dtype=torch.int64, device="cuda"),
               forward_mode=NS(is_target_verify=lambda: True), global_num_tokens_cpu=[width, width])
    batch.spec_info = NS(draft_token=batch.input_ids)
    for _ in range(3):
        rt.observe(batch)
    if overlap:
        graph = BreakableCUDAGraph()
        capture = rt.transfer.capture(cuda_graph=graph, pool=torch.cuda.graph_pool_handle(),
                                      stream=torch.cuda.current_stream())
    else:
        graph = torch.cuda.CUDAGraph()
        capture = torch.cuda.graph(graph, stream=torch.cuda.current_stream())
    with capture:
        rt.observe(batch)
    rt.admit(batch)
    main, gap = fixture(pieces)
    sequences = [main, main, main, gap][:count]
    rows = torch.tensor(sequences, device="cuda").view(count, -1, 4).transpose(0, 1).contiguous()
    flags = torch.empty((len(rows), rt.flags.numel()), dtype=torch.int32, device="cuda")
    for i, row in enumerate(rows):
        batch.input_ids.copy_(row.view(-1))
        rt.verify(batch, 1, 4)
        graph.replay()
        flags[i].copy_(rt.flags)
        batch.seq_lens.add_(4)

    expected = [[122883], [], [], [126979]][:count] if ENABLED else [[] for _ in reqs]
    want = torch.zeros_like(flags)
    for j, (r, tokens, edits) in enumerate(zip(reqs, sequences, expected, strict=True)):
        for pos in edits:
            want[(pos-1)//4, rt.lane * width + 4*j + (pos-1)%4] = 1
        r.output_ids_through_stop = tokens
        rt.receipt(r)
        if rc.TP == 16:
            receipt = r._steering_receipt
        else:
            suffix = ".answers" if j == 2 else ""
            receipt = json.loads(Path(os.environ["STEERING_AUDIT"] + suffix).read_text().splitlines()[-1])
        assert receipt["edits"] == [[p, 5] for p in edits], receipt["edits"][:5]
        assert receipt["immediate"] == [False] * len(edits)
    assert torch.equal(flags, want)
    assert not rt.chains
    print(f"TP{rc.TP} lane={rt.lane} overlap={overlap} 131072 IDs per slot, edits={expected}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Replay needs assertions")
    table = byte_table(Path(os.environ["MODEL_DIR"]) / "tokenizer.json")
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, STEERING_AUDIT=tmp+"/replay"):
        for size in (1, 4):
            for overlap in (False, True):
                with torch.cuda.stream(torch.cuda.Stream()):
                    replay(table, size, overlap)
