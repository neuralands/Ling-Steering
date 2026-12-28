import codecs
import copy
import json
from pathlib import Path

from chunk_boundary import ParagraphStream
from commitment import Commitments
from pondering import ENABLED, Pondering
from retention import CUE, STOPS


def byte_table(path):
    obj = json.loads(Path(path).read_bytes())
    if obj["decoder"]["type"] != "ByteLevel" or obj["model"]["type"] != "BPE":
        raise ValueError("Expected the Ling Flash ByteLevel tokenizer")
    keep = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    inverse = {chr(b): b for b in keep}
    inverse.update({chr(256+i): b for i, b in enumerate(sorted(set(range(256))-keep))})
    table = {i: bytes(inverse[c] for c in tok) for tok, i in obj["model"]["vocab"].items()}
    table.update({x["id"]: x["content"].encode() for x in obj["added_tokens"]})
    return table


class Phase:
    def __init__(self, thinking):
        self.stream = ParagraphStream()
        self.decisions = Commitments() if thinking else None
        self.pondering = Pondering() if thinking and ENABLED else None
        self.decoder = codecs.getincrementaldecoder("utf8")("replace")
        self.closed = False
        self.trailing_cr = False

    def fork(self):
        other = copy.copy(self)
        other.stream = copy.copy(self.stream)
        other.stream.blocks = copy.copy(self.stream.blocks)
        other.stream._buffer = self.stream._buffer.copy()
        other.decisions = copy.copy(self.decisions)
        other.pondering = copy.copy(self.pondering)
        other.decoder = copy.copy(self.decoder)
        return other

    def step(self, token, piece):
        if self.closed or token in STOPS:
            self.pondering = None
            self.closed = True
            return 0
        raw = text = self.decoder.decode(piece)
        if self.trailing_cr and text.startswith("\n"):
            text = text[1:]
        self.trailing_cr = piece.endswith(b"\r")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        paragraph = self.stream.feed(text)
        ready = self.pondering is not None and self.pondering.step(
            self.stream.count, raw, paragraph is not None
        )
        if paragraph is None:
            return 0
        if self.decisions is not None and self.decisions.feed(
            token=paragraph.token, start=paragraph.start, end=paragraph.end, text=paragraph.text
        ):
            return 2
        return 3 if ready else 1


class Chain:
    def __init__(self, start, target, *, need=None):
        self.need = need if target == 1 else None
        self.start = start
        self.phase = Phase(target == 1)
        self.base = 0
        self.pending = ()
        self._preview = None

    def preview(self, length, tokens, table):
        base = length - self.start
        advanced = base - self.base
        if not 0 <= advanced <= len(self.pending):
            raise RuntimeError(f"NEXTN prefix mismatch {self.base=} {base=} {advanced=}")
        if self._preview is not None and advanced == len(self.pending):
            self.phase = self._preview
        else:
            for token in self.pending[:advanced]:
                self.phase.step(token, table.get(token, b"\xef\xbf\xbd"))
        self._preview = None
        if self.need:
            self.need = max(0, self.need - self.pending[:advanced].count(CUE))
        self.base = base
        self.pending = tuple(tokens)
        if self.phase.closed:
            return 0
        pieces = [table.get(t, b"\xef\xbf\xbd") for t in tokens]
        if not any(p.endswith((b"\n", b"\r")) for p in pieces):
            return 0
        if not self.phase.stream._newline and sum(
            p.count(b"\n") + p.count(b"\r") for p in pieces
        ) < 2:
            return 0
        preview = self.phase.fork()
        self._preview = preview
        mask = sum(preview.step(t, p) << (2*i)
                   for i, (t, p) in enumerate(zip(tokens, pieces, strict=True)))
        if mask and self.need is not None:
            remaining = self.need
            for i, token in enumerate(tokens):
                remaining -= token == CUE
                if remaining <= 0:
                    mask |= 1 << (8 + i)
        return mask
