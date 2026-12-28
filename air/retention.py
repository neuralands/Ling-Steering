from array import array
from hashlib import blake2b, sha256

WINDOW = 12_288
COPY = 192
REQUIRED = 9
CUE = 53378
CLOSE = 156904
STOPS = {CLOSE, 156896, 156892, 156895}


try:
    import _steering_ids
except ImportError:
    _steering_ids = None


def flat_ids(ids):
    if _steering_ids is not None:
        return _steering_ids.is_flat(ids)
    return type(ids) is list and all(type(token) is int for token in ids)


def scheduler_ids(ids):
    if type(ids) is list and len(ids) >= 4096 and hasattr(_steering_ids, "transfer_q"):
        buf = array("q", [0]) * len(ids)
        if _steering_ids.transfer_q(ids, buf, False):
            return buf
    return array("q", ids)


def prompt_snapshot(encoded, original):
    if (type(original) is list and len(original) >= 4096
            and type(encoded) is array and encoded.typecode == "q"
            and hasattr(_steering_ids, "transfer_q")
            and _steering_ids.transfer_q(original, encoded, True)):
        return original.copy()
    return list(encoded)


def digest(ids):
    data = None
    if _steering_ids is not None:
        if type(ids) is array and ids.typecode == "q" and hasattr(_steering_ids, "pack_q"):
            data = _steering_ids.pack_q(ids)
        else:
            data = _steering_ids.pack_ids(ids)
    return sha256(data if data is not None else array("i", ids)).hexdigest()


def _cycle(ids, start, end):
    for gap in range(512, (end - start) // 2 + 1):
        if (
            ids[end - gap - 1] != ids[end - 1]
            or ids[end - 2 * gap : end - gap] != ids[end - gap : end]
        ):
            continue
        period = next(
            p
            for p in range(1, gap + 1)
            if gap % p == 0 and ids[end - gap : end - p] == ids[end - gap + p : end]
        )
        first = end - 2 * gap
        while first > start and ids[first - 1] == ids[first + period - 1]:
            first -= 1
        return first + period, period
    raise ValueError("Unverified cycle trigger")


def _copy(ids, start, end):
    suffix = ids[end - COPY : end]
    best = None
    for i in range(end - 2 * COPY, start - 1, -1):
        if ids[i] != suffix[0] or ids[i : i + COPY] != suffix:
            continue
        gap = end - COPY - i
        width = COPY
        while (
            width < gap
            and end - gap - width > start
            and ids[end - width - 1] == ids[end - gap - width - 1]
        ):
            width += 1
        if best is None or end - width < best[0]:
            best = end - width, gap
    return best


def _evidence(ids, end, reason):
    start = max(0, end - WINDOW)
    if reason == 1:
        return "cycle", _cycle(ids, start, end)
    if reason not in (2, 3) or ids[end - 1] != {2: 13, 3: 198}[reason]:
        raise ValueError("Unverified delimiter trigger")
    hit = _copy(ids, start, end)
    if hit:
        return "copy", hit
    if ids[start:end].count(CUE) >= REQUIRED:
        return "cue", None
    raise ValueError("No matching repetition evidence")


def duplicate_ranges(ids):
    data = memoryview(array("i", ids)).cast("B")
    unit = array("i").itemsize
    first = {}
    for j in range(len(ids) - COPY + 1):
        seq = data[j * unit : (j + COPY) * unit]
        i = first.setdefault(blake2b(seq, digest_size=16).digest(), j)
        if j >= i + COPY and data[i * unit : (i + COPY) * unit] == seq:
            yield j, j + COPY


def _merge(ranges):
    merged = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return merged


def _remove(tokenizer, ids, ranges):

    def decode(part):
        return tokenizer.decode(part, skip_special_tokens=False)

    kept = []
    pieces = []
    prev = 0
    for begin, end in ranges + [[len(ids), len(ids)]]:
        part = ids[prev:begin]
        text = decode(part)
        if text.strip():
            if kept:
                kept.append(198)
            kept.extend(part)
            pieces.append(text)
        prev = end
    rendered = "\n".join(pieces)
    if (
        len(kept) > len(ids)
        or decode(kept) != rendered
        or rendered.count("\ufffd") > decode(ids).count("\ufffd")
    ):
        return None
    return kept


def retain(tokenizer, ids, edits):
    if not edits:
        return ids, {}
    regions = []
    spans = []
    previous = 0
    for end, reason in edits:
        if not previous < end <= len(ids):
            raise ValueError("Invalid edit position")
        previous = end
        kind, match = _evidence(ids, end, reason)
        regions.append({"kind": kind, "edit": end, "immediate_close": end == len(ids)})
        if match:
            begin, lag = match
            while end < len(ids) and ids[end] == ids[end - lag]:
                end += 1
            spans.append((begin, end))

    report = {"regions": regions, "removed": 0, "intervals": []}
    if regions[-1]["kind"] == "cue":
        return ids, dict(report, status="cue_preserved")

    ranges = _merge([*spans, *duplicate_ranges(ids)])
    kept = _remove(tokenizer, ids, ranges)
    if kept is None:
        ranges = _merge(spans)
        kept = _remove(tokenizer, ids, ranges)
    if kept is None:
        return ids, dict(report, status="unicode_preserved")
    report.update(status="pruned", intervals=ranges, removed=sum(b - a for a, b in ranges))
    return kept, report
