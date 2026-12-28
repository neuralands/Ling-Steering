from chunk_gate import Chain
from pondering import ENABLED, WIDTH


def check_pondering(tracker, prime, replay, lens, ids):
    seen = 30 * WIDTH
    history = list(range(1000, 1000 + tracker.window))
    ready = 3
    def setup(prefix):
        prime(prefix, seen)
        tracker.new(3, 21, 2)
        tracker.state[3].zero_()
        tracker.ring[3].copy_(tracker.ring[5])
        lens.fill_(21 + seen)
        ids.fill_(17)
        tracker.boundaries.fill_(ready)

    def check(offset, expected):
        lens.fill_(21 + seen + offset)
        writes = replay()
        events = tracker.events[5, seen+offset:seen+offset+4].tolist()
        assert events == expected, (events, expected)
        assert writes[:4] == [int(bool(e)) for e in expected], writes
        assert 5 not in tracker.events[3, seen+offset:seen+offset+4].tolist()

    chain = Chain(21, 1)
    pieces = {17: b" Maybe.\n\n", 18: b" wait", 19: b" data"}
    for i in range(0, seen, 4):
        first = 18 if i % WIDTH == 0 else 19
        assert chain.preview(21 + i, [first, 19, 19, 19], pieces) == 0
    mask = chain.preview(21 + seen, [17, 19, 19, 19], pieces)
    assert mask == (3 if ENABLED else 1)
    setup(history)
    tracker.boundaries[5] = mask
    check(0, [5 if ENABLED else 0, 0, 0, 0])
    assert replay()[4:] == [0] * 4

    for i in range(4):
        setup(history)
        tracker.boundaries[5] = ready << (2 * i)
        check(0, [0]*i + [5] + [0]*(3-i))
        tracker.boundaries[5] = ready << (2 * ((i+1) % 4))
        j = (i+1) % 4
        check(0, [0]*j + [5] + [0]*(3-j))
    for reason, prefix in [
        (1, [17] * 1023),
        (2, [17]*192 + [29]*80 + [17]*191),
        (3, [53378]*128),
        (4, history),
        (5, history),
    ]:
        setup(history[:-len(prefix)] + prefix)
        if reason == 4:
            tracker.boundaries[5] = 2
        check(0, [reason, 0, 0, 0])
        tracker.boundaries.zero_()
        for offset in range(4, 72, 4):
            ids.fill_(100 + offset)
            check(offset, [0]*4)
        tracker.boundaries[5] = 3 | (2 << 2)
        check(72, [3 if reason == 3 else 0, 4, 0, 0])
    setup(history)
    ids[0] = 156896
    check(0, [0]*4)
    ids[0] = 17
    tracker.boundaries[5] = 3 | (2 << 2)
    check(0, [5, 4, 0, 0])
    tracker.new(5, 0)
    assert replay()[:4] == [0]*4
    print("Pondering marks, selectors, priority, rollback, cooldown and slot reuse passed")

    seen = 6140
    ready = 0xF00 | 85
    setup(history[-seen:])
    check(0, [0, 0, 0, 6])
    assert replay()[4:] == [0]*4
    for i in range(4):
        seen = 6143 - i
        setup(history[-seen:])
        check(0, [0]*i + [6] + [0]*(3-i))
        assert replay()[4:] == [0]*4
        tracker.boundaries[5] = 85
        check(0, [0]*4)
        tracker.boundaries[5] = 0x800 | 64
        check(0, [0, 0, 0, 6])
    seen = 6143
    setup(history[-seen:])
    tracker.boundaries[5] = 0x200 | 85
    check(0, [0, 6, 0, 0])
    for mark, expected in ((0, 0), (1, 6), (2, 4), (3, 5)):
        setup(history[-seen:])
        tracker.boundaries[5] = 256 | mark
        check(0, [expected, 0, 0, 0])
    setup(history[-seen:])
    ids[0] = 156904
    check(0, [0]*4)
    setup(history[-seen:])
    check(0, [6, 0, 0, 0])
    for offset in range(4, 76, 4):
        ids.fill_(100+offset)
        check(offset, [0]*4)
    setup(history[-seen:-1023] + [17]*1023)
    check(0, [1, 0, 0, 0])
    setup(history[-seen:-128] + [53378]*128)
    check(0, [3, 0, 0, 0])
    tracker.boundaries.zero_()
    print("Long-call threshold, mixed slots, rollback, cooldown and priority passed")
