import re
from dataclasses import dataclass


_SPEAKER = r"(?:i(?:'ll| will| am going to|'m going to| shall)|we(?:'ll| will| are going to|'re going to)|let me|let's)"
_ADV = r"(?:(?:just|now|finally|directly|simply|go ahead and) ){0,2}"
_ANSWER = (
    r"(?:(?:give|provide|deliver|send|present|state|write|craft|put|do|produce|output|submit) "
    r"(?:(?:a|an|my|the|our) )?(?:(?:honest|brief|concise|direct|best|short) )?"
    r"(?:final (?:answer|response|reply|summary|message)|answer|final)"
    r"|answer (?:now|directly|honestly)|respond to the user)"
    r"(?: (?:now|directly|with (?:low|high|moderate) confidence|noting uncertainty))?"
)
_FINISH = (
    r"(?:(?:call|use|invoke) (?:the )?(?:finish|submit_solution|final_answer)(?: tool)?"
    r"|finali[sz]e"
    r"|(?:finish|finali[sz]e|submit|conclude|wrap up)"
    r"(?: (?:this task|the task|the answer|the solution|the response)"
    r"| with (?:a |the |my )?(?:brief |final |concise )?(?:summary|answer|response)))(?: now)?"
)
_COMMIT = re.compile(
    rf"(?:^|(?<=[.!。！])\s+)(?:(?:ok|okay|alright|now|so|therefore|thus|finally|well)[, ]+){{0,2}}"
    rf"(?P<phrase>{_SPEAKER} {_ADV}(?:(?P<answer>{_ANSWER})|{_FINISH}))\s*(?:[.!。！](?= |\Z)|\Z)",
    re.I,
)


def classify(text: str) -> str | None:
    clean = text.rstrip().replace("’", "'").replace("*", " ")
    if (
        clean.count('"') % 2
        or clean.count("“") != clean.count("”")
        or clean.count("`") % 2
    ):
        return None
    clean = re.sub(r"`(finish|submit_solution|final_answer)`", r" \1 ", clean, flags=re.I)
    clean = re.sub(r"(?<=\bfinish)\(\)", "  ", clean, flags=re.I)
    match = _COMMIT.search(" ".join(clean.split()))
    if not match:
        return None
    return "answer" if match["answer"] else "finish"


@dataclass(frozen=True, slots=True)
class Trigger:
    first_token: int
    token: int
    label: str
    target: str = "</think>"


class Commitments:

    def __init__(self):
        self.first_token = None
        self.fired = False
        self._end = 0

    def feed(self, *, token: int, start: int, end: int, text: str) -> Trigger | None:
        if self.fired or start < self._end:
            return None
        if end != start + len(text) or end <= start or token < 1:
            raise ValueError("invalid paragraph offsets or token position")
        self._end = end
        label = classify(text)
        if not label:
            return None
        if self.first_token is None:
            self.first_token = token
            return None
        self.fired = True
        return Trigger(self.first_token, token, label)


def main():
    import sys
    import json
    from dataclasses import asdict

    state = Commitments()
    for line in sys.stdin:
        if event := state.feed(**json.loads(line)):
            print(json.dumps(asdict(event)), flush=True)


if __name__ == "__main__":
    main()
