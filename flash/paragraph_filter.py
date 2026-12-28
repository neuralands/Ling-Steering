from dataclasses import dataclass
import re

from chunk_boundary import parser

MIN_CHARS = 512
MIN_BLOCKS = 4
_PROTECTED = re.compile(r"(?m)^(?: {4}|\t| {0,3}(?:>|\||~~~|```|\$\$|\\\[))|<\|?tool_call\b")


@dataclass(frozen=True)
class Piece:
    start: int
    end: int
    text: str
    gap: str


def paragraphs(text):
    if "\r" in text:
        return
    offsets = [0] + [m.end() for m in re.finditer("\n", text)] + [len(text)]
    until = 0
    for block in parser.parse(text):
        if block.level or not block.map or block.nesting == -1:
            continue
        start, end = (offsets[line] for line in block.map)
        if start < until or text[until:start].strip("\n") or (start == until and start):
            yield None
        until = end
        body = text[start:end].rstrip("\n")
        if (
            block.type != "paragraph_open"
            or not body.strip()
            or _PROTECTED.search(body)
            or not any(c.isalpha() for c in body)
        ):
            yield None
            continue
        while end < len(text) and text[end] == "\n":
            end += 1
        yield Piece(start, end, body, text[start + len(body) : end])


class History:
    def __init__(self):
        self.edges = [{}]
        self.links = [-1]
        self.lengths = [0]
        self.tail = 0

    def _append(self, value):
        parent = self.tail
        node = self.tail = len(self.edges)
        self.edges.append({})
        self.lengths.append(self.lengths[parent] + 1)
        self.links.append(0)
        while parent >= 0 and value not in self.edges[parent]:
            self.edges[parent][value] = node
            parent = self.links[parent]
        if parent < 0:
            return
        dest = self.edges[parent][value]
        if self.lengths[dest] == self.lengths[parent] + 1:
            self.links[node] = dest
            return
        clone = len(self.edges)
        self.edges.append(self.edges[dest].copy())
        self.lengths.append(self.lengths[parent] + 1)
        self.links.append(self.links[dest])
        while parent >= 0 and self.edges[parent].get(value) == dest:
            self.edges[parent][value] = clone
            parent = self.links[parent]
        self.links[node] = self.links[dest] = clone

    def extend(self, pieces):
        for part in pieces:
            if part:
                self._append(part.text)
                self._append(part.gap)
            else:
                self._append(None)
        self._append(None)

    def runs(self, pieces, minimum=1):
        state = length = 0
        for i, part in enumerate(pieces):
            if not part:
                state = length = 0
                continue
            for value in (part.text, part.gap):
                while state and value not in self.edges[state]:
                    state = self.links[state]
                    length = self.lengths[state]
                if value in self.edges[state]:
                    state = self.edges[state][value]
                    length += 1
                else:
                    length = 0
                if length >= 2 * minimum - 1 and value == part.text:
                    first = pieces[i - (length - 1) // 2].start
                    yield first, part.end, part.start + len(part.text) - first


def duplicate(text, previous):
    if len(text) < MIN_CHARS or text.count("\n") < MIN_BLOCKS - 1:
        return False
    stride = MIN_CHARS // 2
    anchors = None
    current = None
    for old in reversed(previous):
        if len(old) < MIN_CHARS:
            continue
        if anchors is None:
            anchors = tuple(
                {text[i : i + stride] for i in range(0, len(text) - stride + 1, stride)}
            )
        if not any(a in old for a in anchors):
            continue
        if current is None:
            current = list(paragraphs(text))
            if sum(p is not None for p in current) < MIN_BLOCKS:
                return False
        idx = History()
        idx.extend(current if old == text else paragraphs(old))
        if any(n >= MIN_CHARS for _, _, n in idx.runs(current, MIN_BLOCKS)):
            return True
    return False


def closed_thought(tokenizer, ids, edits, history):
    from retention import retain

    retained, report = retain(tokenizer, ids, edits)
    if retained and history:
        text = tokenizer.decode(retained, skip_special_tokens=False)
        if duplicate(text, history):
            return [], dict(report, status="paragraph_clear", removed=len(ids))
    return retained, report
