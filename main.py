# Exact 15-puzzle solver: A* with additive disjoint pattern databases.
#
# Two partitions of the fifteen tiles into three groups of five
# (rows, and the transposed columns). For each group a pattern table
# holds, for every placement of its five tiles, the exact fewest moves
# of those tiles needed to bring them home (blank moves through other
# tiles are free), minimised over blank position. The three group
# values of a partition add up to an admissible heuristic; the search
# uses the larger of the two partitions. Tables are stored as the
# excess over the group's Manhattan sum (small numbers, deflate well)
# in tables.txt, base64, and unpacked once per run.
#
# A* uses a bucket queue keyed by f = g + h (integers, bounded by the
# solution depth) and a transposition dict on the 64-bit board, so the
# first time the solved board is popped its g is proven optimal: the
# heuristic never overshoots, by the pattern-database argument above.

import base64
import os
import zlib

GROUPS = (
    (1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15),
    (1, 5, 9, 13, 2), (3, 6, 7, 10, 14), (4, 8, 11, 12, 15),
)
# Per tile: (group in partition 1, index shift, group in partition 2,
# index shift). Index packs the five tile positions in 4 bits each.
TG = [None] * 16
for gi, group in enumerate(GROUPS):
    for i, t in enumerate(group):
        part = gi // 3
        entry = list(TG[t]) if TG[t] else [0, 0, 0, 0]
        entry[part * 2] = gi
        entry[part * 2 + 1] = 20 * (gi % 3) + 4 * i
        TG[t] = tuple(entry)
# Manhattan distance of each tile from each cell.
MD = [[0] * 16 for _ in range(16)]
for t in range(1, 16):
    hr, hc = divmod(t - 1, 4)
    for cell in range(16):
        r, c = divmod(cell, 4)
        MD[t][cell] = abs(r - hr) + abs(c - hc)
NB = []
for p in range(16):
    r, c = divmod(p, 4)
    n = []
    if r > 0: n.append(p - 4)
    if r < 3: n.append(p + 4)
    if c > 0: n.append(p - 1)
    if c < 3: n.append(p + 1)
    NB.append(tuple(n))


def load_tables():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "tables.txt"), "rb") as f:
        blob = base64.b64decode(f.read())
    raw = zlib.decompress(blob)
    step = 1 << 20
    return [raw[i * step:(i + 1) * step] for i in range(6)]


TABLES = load_tables()


def solve(board):
    state = 0
    pos = [0] * 16
    for i, t in enumerate(board):
        state |= t << (4 * i)
        pos[t] = i
    if state == 0x0FEDCBA987654321:
        return 0
    idx = [0] * 6
    man = [0] * 6
    for gi, group in enumerate(GROUPS):
        v = 0
        m = 0
        for i, t in enumerate(group):
            v |= pos[t] << (4 * i)
            m += MD[t][pos[t]]
        idx[gi] = v
        man[gi] = m
    ip1 = idx[0] | idx[1] << 20 | idx[2] << 40
    ip2 = idx[3] | idx[4] << 20 | idx[5] << 40
    t0, t1, t2, t3, t4, t5 = TABLES
    h1 = man[0] + t0[idx[0]] + man[1] + t1[idx[1]] + man[2] + t2[idx[2]]
    h2 = man[3] + t3[idx[3]] + man[4] + t4[idx[4]] + man[5] + t5[idx[5]]
    h = h1 if h1 > h2 else h2
    # node: (g, state, blank, ip1, ip2, h1, h2)
    buckets = {h: [(0, state, pos[0], ip1, ip2, h1, h2)]}
    seen = {state: 0}
    f = h
    tab = TABLES
    while True:
        bucket = buckets.get(f)
        while not bucket:
            f += 1
            bucket = buckets.get(f)
        g, state, blank, ip1, ip2, h1, h2 = bucket.pop()
        if seen.get(state, 999) < g:
            continue
        if state == 0x0FEDCBA987654321:
            return g
        ng = g + 1
        bs = 4 * blank
        for nb in NB[blank]:
            ns4 = 4 * nb
            t = (state >> ns4) & 15
            nstate = state ^ (t << ns4) ^ (t << bs)
            if seen.get(nstate, 999) <= ng:
                continue
            g1, shift1, g2, shift2 = TG[t]
            dman = MD[t][blank] - MD[t][nb]
            nip1 = ip1 ^ (nb << shift1) ^ (blank << shift1)
            nip2 = ip2 ^ (nb << shift2) ^ (blank << shift2)
            gs1 = 20 * (g1 % 3)
            gs2 = 20 * (g2 % 3)
            nh1 = h1 + dman + tab[g1][(nip1 >> gs1) & 0xFFFFF] \
                - tab[g1][(ip1 >> gs1) & 0xFFFFF]
            nh2 = h2 + dman + tab[g2][(nip2 >> gs2) & 0xFFFFF] \
                - tab[g2][(ip2 >> gs2) & 0xFFFFF]
            seen[nstate] = ng
            nh = nh1 if nh1 > nh2 else nh2
            nf = ng + nh
            if nf < f:
                # The min-over-blank tables make h admissible but not
                # perfectly consistent, so a better f can appear below
                # the current bucket pointer; step back to it.
                f = nf
            node = (ng, nstate, nb, nip1, nip2, nh1, nh2)
            b = buckets.get(nf)
            if b is None:
                buckets[nf] = [node]
            else:
                b.append(node)


def main():
    inp = None
    try:
        for name in os.listdir("/input"):
            if name.endswith(".in"):
                inp = "/input/" + name
                break
    except OSError:
        pass
    if inp:
        with open(inp, "rb") as fh:
            data = fh.read()
    else:
        import sys
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    out = []
    for i in range(0, len(nums) - 15, 16):
        out.append(str(solve(nums[i:i + 16])))
    text = "\n".join(out) + "\n"
    if inp:
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + os.path.basename(inp)[:-3] + ".out", "w") as fh:
            fh.write(text)
    else:
        import sys
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
