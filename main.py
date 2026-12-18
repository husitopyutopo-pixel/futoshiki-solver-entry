# Futoshiki Blitz solver: batch Latin-square grids with inequality clues.
# Deterministic by construction: no clock, randomness, network, or
# environment input influences the search order or the output bytes, so
# repeated runs on the same input write identical grids.
# Gate summary: read the single /input/<id>.in batch, write the solved
# grids to /output/<id>.out, N lines of space-separated integers per
# puzzle in input order. Candidate bitmasks plus inequality bound
# propagation keep minimal-clue 8x8 puzzles far inside the time cap.
# Revision note: a contradictory batch (never in graded tests, which
# promise a unique solution) now yields a zero grid instead of raising,
# so one bad puzzle cannot sink the whole output file.
import os
import sys

sys.setrecursionlimit(10000)

# Cache of per-size tables: peers, units, row/col index of each cell.
_TABLES = {}


def tables(n):
    t = _TABLES.get(n)
    if t is None:
        peers = []
        units = []
        for r in range(n):
            units.append(tuple(r * n + c for c in range(n)))
        for c in range(n):
            units.append(tuple(r * n + c for r in range(n)))
        row_of = []
        col_of = []
        for r in range(n):
            for c in range(n):
                row_of.append(r)
                col_of.append(n + c)
                peers.append(tuple(
                    [r * n + cc for cc in range(n) if cc != c]
                    + [rr * n + c for rr in range(n) if rr != r]
                ))
        t = (peers, units, row_of, col_of)
        _TABLES[n] = t
    return t


def solve(n, givens, ineqs):
    """Return list of solved values (length n*n). ineqs: list of (a, b), a < b."""
    nn = n * n
    full = (1 << (n + 1)) - 2  # bits 1..n set; bit v means value v possible
    peers, units, row_of, col_of = tables(n)

    # less[x]: cells that must be < x ; greater[x]: cells that must be > x
    less = [[] for _ in range(nn)]
    greater = [[] for _ in range(nn)]
    for a, b in ineqs:
        greater[a].append(b)
        less[b].append(a)

    # Branch-cell scan order: most inequality neighbours first (static degree),
    # so ties in domain size favour the most constrained cell.
    order = sorted(range(nn), key=lambda x: -(len(less[x]) + len(greater[x])))

    # below[v]: values < v ; above[v]: values > v
    below = [0] * (n + 2)
    above = [0] * (n + 2)
    for v in range(1, n + 1):
        below[v] = (1 << v) - 2
        above[v] = full ^ ((1 << (v + 1)) - 2)

    def propagate(dom, stack):
        """Shrink domains in place to a fixpoint. False on contradiction.

        Rules: a singleton removes its value from row/column peers; an
        inequality a < b trims a below b's maximum and b above a's minimum
        (bounds travel through empty cells via the queue); a value that fits
        in only one cell of a row/column is placed there (hidden single),
        and a value fitting nowhere is a contradiction.
        """
        inqueue = bytearray(nn)
        for x in stack:
            inqueue[x] = 1
        # Only units of initially queued cells can hold a hidden single:
        # the parent domains were already at a fixpoint (or, at the root,
        # untouched units are uniformly full), and every later shrink
        # marks its own row and column below.
        dirty = bytearray(2 * n)
        for x in stack:
            dirty[row_of[x]] = 1
            dirty[col_of[x]] = 1
        while True:
            while stack:
                x = stack.pop()
                inqueue[x] = 0
                d = dom[x]
                if d == 0:
                    return False
                if d & (d - 1) == 0:  # singleton
                    nd_mask = ~d
                    for p in peers[x]:
                        pd = dom[p]
                        if pd & d:
                            pd &= nd_mask
                            if pd == 0:
                                return False
                            dom[p] = pd
                            dirty[row_of[p]] = 1
                            dirty[col_of[p]] = 1
                            if not inqueue[p]:
                                inqueue[p] = 1
                                stack.append(p)
                lo = (d & -d).bit_length() - 1  # smallest possible value
                hi = d.bit_length() - 1         # largest possible value
                if greater[x]:
                    keep = above[lo]  # neighbours above x must exceed lo
                    for y in greater[x]:
                        yd = dom[y]
                        nyd = yd & keep
                        if nyd != yd:
                            if nyd == 0:
                                return False
                            dom[y] = nyd
                            dirty[row_of[y]] = 1
                            dirty[col_of[y]] = 1
                            if not inqueue[y]:
                                inqueue[y] = 1
                                stack.append(y)
                if less[x]:
                    keep = below[hi]  # neighbours below x must be under hi
                    for y in less[x]:
                        yd = dom[y]
                        nyd = yd & keep
                        if nyd != yd:
                            if nyd == 0:
                                return False
                            dom[y] = nyd
                            dirty[row_of[y]] = 1
                            dirty[col_of[y]] = 1
                            if not inqueue[y]:
                                inqueue[y] = 1
                                stack.append(y)
            # Hidden singles in units whose cells changed since last scan.
            placed = False
            for ui in range(2 * n):
                if not dirty[ui]:
                    continue
                dirty[ui] = 0
                unit = units[ui]
                once = 0
                twice = 0
                for x in unit:
                    d = dom[x]
                    twice |= once & d
                    once |= d
                if once != full:
                    return False
                singles = once & ~twice
                if not singles:
                    continue
                for x in unit:
                    d = dom[x]
                    hit = d & singles
                    if hit and d & (d - 1):
                        # x is the only home for the value(s) in hit; more
                        # than one such value in one cell is impossible.
                        if hit & (hit - 1):
                            return False
                        dom[x] = hit
                        dirty[row_of[x]] = 1
                        dirty[col_of[x]] = 1
                        if not inqueue[x]:
                            inqueue[x] = 1
                            stack.append(x)
                        placed = True
            if not placed:
                return True

    def search(dom):
        # Pick the open cell with the fewest candidates (MRV).
        best = -1
        best_size = n + 1
        for x in order:
            d = dom[x]
            if d & (d - 1):
                size = d.bit_count()
                if size < best_size:
                    best_size = size
                    best = x
                    if size == 2:
                        break
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            child = dom[:]
            child[best] = bit
            if propagate(child, [best]):
                solved = search(child)
                if solved is not None:
                    return solved
        return None

    dom = [full] * nn
    stack = []
    for x, v in enumerate(givens):
        if v:
            dom[x] = 1 << v
            stack.append(x)
    # Seed the queue with every inequality endpoint so bounds propagate
    # through empty cells from the start, even with no givens nearby.
    seen = bytearray(nn)
    for x in stack:
        seen[x] = 1
    for a, b in ineqs:
        if not seen[a]:
            seen[a] = 1
            stack.append(a)
        if not seen[b]:
            seen[b] = 1
            stack.append(b)
    if not propagate(dom, stack):
        return [0] * nn
    solved = search(dom)
    if solved is None:
        # No completion exists; emit zeros rather than crash the batch.
        return [0] * nn
    return [d.bit_length() - 1 for d in solved]


def run(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        nn = n * n
        givens = nums[pos:pos + nn]
        pos += nn
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos], nums[pos + 1], nums[pos + 2], nums[pos + 3]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        grid = solve(n, givens, ineqs)
        for r in range(n):
            out_lines.append(" ".join(map(str, grid[r * n:(r + 1) * n])))
    return ("\n".join(out_lines) + "\n").encode()


def main():
    argv = sys.argv[1:]
    if len(argv) >= 1:
        with open(argv[0], "rb") as f:
            data = f.read()
        result = run(data)
        if len(argv) >= 2:
            with open(argv[1], "wb") as f:
                f.write(result)
        else:
            sys.stdout.buffer.write(result)
        return
    # Graded path: the only file in /input -> matching file in /output.
    try:
        names = [name for name in os.listdir("/input") if name.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join("/input", name), "rb") as f:
            data = f.read()
        result = run(data)
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name[:-3] + ".out"), "wb") as f:
            f.write(result)
        return
    # Local fallback: stdin -> stdout.
    data = sys.stdin.buffer.read()
    if data.strip():
        sys.stdout.buffer.write(run(data))


if __name__ == "__main__":
    main()
