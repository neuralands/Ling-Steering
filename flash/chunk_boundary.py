import re
from dataclasses import dataclass

from markdown_it import MarkdownIt

parser = MarkdownIt("commonmark").enable("table").disable("inline")


@dataclass(frozen=True)
class Block:
    kind: str
    text: str
    start: int
    end: int


_ITEM = re.compile(r"""[0-9]{1,9}([.)]) (?=[A-Za-z"'])|([-+*]) (?=[A-Za-z"'])""")
_PLAIN = re.compile(r"""[A-Za-z"']|\[[a-zA-Z0-9_ ]+\]\s*\Z""")
_OPEN = re.compile(r" {0,3}(`{3,}|~{3,})")
_BLANK = re.compile(r"[ \t]*\n?\Z")


def item(line):
    m = _ITEM.match(line)
    return m[m.lastindex] if m else None


class Blocks:

    def __init__(self):
        self.offset = 0
        self.lines = []
        self.partial = []
        self._reset()

    def __copy__(self):
        other = type(self)()
        other.__dict__.update(self.__dict__)
        other.lines = self.lines.copy()
        other.partial = self.partial.copy()
        return other

    @property
    def pending(self):
        return "".join(self.lines) + "".join(self.partial)

    def _reset(self):
        self.kind = None
        self.bullet = None
        self.fence = None
        self.separated = False

    def _start(self, line):
        self.separated = False
        if _PLAIN.match(line):
            self.kind = "paragraph"
        elif mark := item(line):
            self.kind = "ordered_list" if mark in ".)" else "bullet_list"
            self.bullet = mark
        elif (m := _OPEN.match(line)) and (
            m[1][0] == "~" or "`" not in line[m.end() :]
        ):
            self.kind = "fence"
            self.fence = m[1]
        else:
            return False
        return True

    def _continue(self, line):
        if self.kind == "native" or "\r" in line:
            return False
        if self.fence:
            body = line.lstrip(" ")
            if (
                len(line) - len(body) <= 3
                and body.startswith(self.fence)
                and not body.lstrip(self.fence[0]).strip(" \t\n")
            ):
                self.fence = None
                self.separated = True
            return True
        if _BLANK.fullmatch(line):
            self.separated = True
            return True
        if self.kind is None:
            return self._start(line)
        if self.bullet:
            if self.bullet == item(line):
                self.separated = False
                return True
            return False
        return (
            self.kind == "paragraph" and not self.separated and bool(_PLAIN.match(line))
        )

    def _emit(self, text, kind):
        start = self.offset
        self.offset += len(text)
        return Block(kind, text, start, self.offset)

    def feed(self, text):
        if "\n" not in text:
            if text:
                self.partial.append(text)
            return []
        pieces = text.split("\n")
        pieces[0] = "".join(self.partial) + pieces[0]
        tail = pieces.pop()
        self.partial = [tail] if tail else []
        out = []
        if any("\r" in part for part in pieces):
            self.lines.extend(x + "\n" for x in pieces)
            return self._parse("".join(self.lines), False)
        for i, part in enumerate(pieces):
            line = part + "\n"
            if self._continue(line):
                self.lines.append(line)
                continue
            if self.separated and self.kind and _PLAIN.match(line):
                out.append(self._emit("".join(self.lines), self.kind))
                self.lines = [line]
                self._reset()
                self._start(line)
                continue
            self.lines.extend(x + "\n" for x in pieces[i:])
            out.extend(self._parse("".join(self.lines), False))
            break
        return out

    def finish(self):
        src = self.pending
        self.partial = []
        return self._parse(src, True)

    def _parse(self, src, final):
        tokens = [
            t for t in parser.parse(src) if t.level == 0 and t.map and t.nesting != -1
        ]
        positions = [0] + [i + 1 for i, c in enumerate(src) if c == "\n"]
        if tokens and tokens[-1].map[0] >= len(positions) and "\r" in src:
            positions = [0] + [m.end() for m in re.finditer(r"\r\n?|\n", src)]
        cuts = [
            (positions[b.map[0]], a.type.removesuffix("_open"))
            for a, b in zip(tokens, tokens[1:])
        ]
        if final and src:
            cuts.append(
                (len(src), tokens[-1].type.removesuffix("_open") if tokens else "other")
            )
        out = []
        last = 0
        for end, kind in cuts:
            out.append(self._emit(src[last:end], kind))
            last = end
        self._reset()
        self.lines = []
        if last < len(src):
            self.lines = [s + "\n" for s in src[last:-1].split("\n")]
            if not all(self._continue(line) for line in self.lines):
                self.kind = "native"
                self.fence = None
                self.bullet = None
                self.separated = False
        return out


_BLANK_END = re.compile(r"\n[ \t]*\n\Z")


@dataclass(frozen=True, slots=True)
class Paragraph:
    token: int
    start: int
    end: int
    text: str


class ParagraphStream:

    def __init__(self):
        self.blocks = Blocks()
        self.count = 0
        self.closed = False
        self._buffer = []
        self._newline = False

    def feed(self, delta: str) -> Paragraph | None:
        if self.closed:
            return None
        self.count += 1
        if "</think>" in delta or "<tool_call>" in delta:
            self.closed = True
            self._buffer.clear()
            return None

        self._buffer.append(delta)
        if not delta.endswith("\n"):
            if delta.strip(" \t"):
                self._newline = False
            return None
        blank = (self._newline and not delta[:-1].strip(" \t")) or _BLANK_END.search(delta)
        self._newline = True
        if not blank:
            return None

        b = self.blocks
        b.feed("".join(self._buffer))
        self._buffer.clear()
        if (
            len(b.lines) < 2
            or b.lines[-1].strip(" \t\n")
            or not b.lines[-2].strip(" \t\n")
            or b.kind not in ("paragraph", "native")
        ):
            return None
        text = b.pending
        if not _BLANK_END.search(text):
            return None
        if b.kind == "native":
            tops = [
                t for t in parser.parse(text)
                if t.level == 0 and t.map and t.nesting != -1
            ]
            if len(tops) != 1 or tops[0].type != "paragraph_open":
                return None
        return Paragraph(self.count, b.offset, b.offset + len(text), text)


def main():
    import argparse
    import json
    import sys
    from dataclasses import asdict

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--paragraphs", action="store_true",
                     help="read one JSON string per accepted thinking token and emit eligible paragraphs")
    args = cli.parse_args()

    def emit(event):
        print(json.dumps(asdict(event), ensure_ascii=False), flush=True)

    if args.paragraphs:
        stream = ParagraphStream()
        for line in sys.stdin:
            delta = json.loads(line)
            if not isinstance(delta, str):
                cli.error("expected one JSON string per line")
            if event := stream.feed(delta):
                emit(event)
            if stream.closed:
                break
    else:
        blocks = Blocks()
        for line in sys.stdin:
            for block in blocks.feed(line):
                emit(block)
        for block in blocks.finish():
            emit(block)


if __name__ == "__main__":
    main()
