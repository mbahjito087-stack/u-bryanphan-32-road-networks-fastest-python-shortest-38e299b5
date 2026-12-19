import sys
from heapq import heappop, heappush

# Multi-source Dijkstra over up to 32 directed road maps.
# All hubs start at distance zero, so one heap run per map gives
# every node's distance from its nearest hub.  Edge weights are
# non-negative, which is exactly what Dijkstra needs (zero-weight
# roads are fine too).  Unreached nodes keep the INF sentinel and
# are excluded from both the count and the distance sum.


def solve() -> None:
    data = sys.stdin.buffer.read()
    if not data:
        # Some harnesses hand the case over as a file under /input
        # instead of on stdin; only look there when stdin is empty
        # so the normal path pays nothing for the fallback.
        import glob

        for path in sorted(glob.glob("/input/*.in")):
            with open(path, "rb") as fh:
                data = fh.read()
            if data:
                break
    if not data:
        return

    # One C-level pass turns the whole input into ints; after that
    # a plain index walks the list, which beats re-splitting lines.
    nums = list(map(int, data.split()))
    pos = 1
    out_lines = []

    for _ in range(nums[0]):
        n = nums[pos]
        m = nums[pos + 1]
        s = nums[pos + 2]
        pos += 3

        hubs = nums[pos:pos + s]
        pos += s

        # Strided slices pull the u / v / w columns out in C, so the
        # Python loop only does one append per road.  Roads are
        # stored as (weight, target) pairs for the relaxation below.
        adj = [[] for _ in range(n)]
        seg = nums[pos:pos + 3 * m]
        pos += 3 * m
        for u, v, w in zip(seg[0::3], seg[1::3], seg[2::3]):
            adj[u].append((w, v))

        INF = 1 << 62
        dist = [INF] * n
        heap = []
        for h in hubs:
            if dist[h]:
                dist[h] = 0
                heap.append((0, h))

        settled = 0
        while heap:
            d, u = heappop(heap)
            if d != dist[u]:
                continue
            settled += 1
            if settled == n:
                break
            for w, v in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heappush(heap, (nd, v))

        # Builtin count/sum sweep dist in C; unreachable nodes still
        # hold INF, so subtract their sentinel contribution back out.
        missed = dist.count(INF)
        out_lines.append(f"{n - missed} {sum(dist) - missed * INF}")

    sys.stdout.write("\n".join(out_lines))


if __name__ == "__main__":
    solve()
