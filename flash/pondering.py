from bisect import bisect_left
from itertools import accumulate
import os
import re

WIDTH = 4096
THRESHOLD = 31
ENABLED = os.getenv("SGLANG_CHUNK128_PONDERING", "1") == "1"

doubt = (r"(?:not|less) (?:at all |really |entirely |quite )?(?:sure|certain|confident|clear)|uncertain(?:ty)?|unsure|unclear|doubt(?:ful)?|(?:don['’]t|do not|cannot|can['’]t|couldn['’]t) (?:really |quite )?(?:tell|see how|figure out|decide|determine|know|recall|remember|be sure|resolve|verify|confirm|find|solve)|no (?:idea|clue|way to know)|guess(?:ing)?|low confidence|might be wrong|may be wrong|confus(?:ed|ing|ion)")
hedge = (r"maybe|perhaps|possibly|probably|might|presumably|could be|i suspect|seems? (?:to|like)|i wonder|likely|plausible")
reopen = (r"wait|hold on|reconsider(?:ing)?|recheck|rethink|revisit|let(?: me|['’]s) (?:double[- ]?check|check|re-?read|think|go back|see|try|verify|look at|analy[sz]e|review|consider)|(?:once|check|think|try|read|look|verify|start|back) again|on (?:the )?other hand|but (?:then|if|maybe|perhaps|what|why|how)|what if|alternatively|another (?:approach|possibility|way|idea|interpretation)|going back")
stuck = (r"going (?:around )?in circles|going nowhere|stuck|at a loss|wasting (?:time|tokens)|no progress|dead end|out of ideas|running out of (?:ideas|time|tokens)|overthink(?:ing)?|no luck|give up|give it up|back to square one|not getting anywhere|repeating myself|keep repeating|too much time|taking too long")

CUE = re.compile(r'\b(?:' + '|'.join([doubt, reopen, stuck, hedge]) + r')\b', re.I)


class Pondering:

    def __init__(self):
        self.count = 0
        self.last = -1
        self.blocks = ()
        self.tail = []

    def __copy__(self):
        other = Pondering()
        other.count, other.last = self.count, self.last
        other.blocks = self.blocks
        other.tail = self.tail.copy()
        return other

    def step(self, position, delta, boundary):
        if self.count >= THRESHOLD:
            return boundary
        if (position - 1) % WIDTH == 0 and self.tail:
            self.blocks += ("".join(self.tail),)
            self.tail.clear()
        self.tail.append(delta)
        if not boundary:
            return False

        block = (position - 1) // WIDTH
        if self.last != block:
            first = block - len(self.blocks)
            edges = tuple(accumulate(map(len, self.blocks)))
            text = "".join(self.blocks + ("".join(self.tail),))
            for match in CUE.finditer(text):
                end = first + bisect_left(edges, match.end())
                if self.last != end:
                    self.last = end
                    self.count += 1
                    if end == block or self.count >= THRESHOLD:
                        break
        self.blocks = ()
        self.tail.clear()
        return self.count >= THRESHOLD
