import functools
import hashlib
import json
import lzma
import math
import sys

_s0_FULL = (1 << 20) - 1

def _s0_need(ok, message):
    if not ok:
        raise ValueError(message)

def _s0_uint(x):
    return type(x) is int and x >= 0

def _s0_bits(x):
    while x:
        b = x & -x
        yield (b.bit_length() - 1)
        x ^= b

def _s0_submasks(x):
    s = 0
    while True:
        yield s
        if s == x:
            return
        s = s - x & x

def _s0_transformations(group):
    if group == 'ID':
        return (0,)
    if group == 'FY':
        return (0, 2)
    if group == 'FX':
        return (0, 1)
    if group == 'ROT180':
        return (0, 3)
    if group == 'D2':
        return (0, 1, 2, 3)
    raise ValueError('forbidden symmetry group')

def _s0_move_mask(m, w, h, g):
    out = 0
    for i in _s0_bits(m):
        y, x = divmod(i, w)
        if g & 1:
            x = w - 1 - x
        if g & 2:
            y = h - 1 - y
        out |= 1 << x + w * y
    return out

def _s0_alternating(m, w, switches):
    result = 0
    for q in _s0_bits(switches):
        y, x = divmod(q, w - 1)
        a = x + w * y
        z = m >> a & 3
        t = m >> a + w & 3
        if z == 1 and t == 2 or (z == 2 and t == 1):
            result |= 1 << q
    return result

def _s0_states(w, h, switches):
    for m in range(1 << w * h):
        if switches:
            for s in _s0_submasks(_s0_alternating(m, w, switches)):
                yield (m, s)
        else:
            yield (m, 0)

def _s0_state_orbit(m, s, w, h, group):
    return tuple(sorted({(_s0_move_mask(m, w, h, g), _s0_move_mask(s, w - 1, h - 1, g)) for g in _s0_transformations(group)}))

@functools.lru_cache(maxsize=1)
def _s0_geometry():
    boundary = tuple((i for i in range(20) if divmod(i, 5)[1] in (0, 4) or divmod(i, 5)[0] in (0, 3)))
    pairs = tuple(((i, j) for i in boundary for j in boundary if i <= j))
    _s0_need(len(boundary) == 14, 'boundary contraction')
    _s0_need(len(pairs) == 105, 'incorrect raw partition width')
    feature = {p: 1 << k for k, p in enumerate(pairs)}
    bmask = sum((1 << i for i in boundary))
    clique = {0: 0}
    for i in boundary:
        for mask, value in tuple(clique.items()):
            extra = feature[i, i]
            for j in _s0_bits(mask):
                extra |= feature[min(i, j), max(i, j)]
            clique[mask | 1 << i] = value | extra
    _s0_need(clique[bmask] == (1 << 105) - 1, 'incomplete raw features')
    perms = {}
    for g in (1, 2, 3):
        moved = [(4 - i % 5 if g & 1 else i % 5) + 5 * (3 - divmod(i, 5)[0] if g & 2 else divmod(i, 5)[0]) for i in range(20)]
        images = [feature[tuple(sorted((moved[i], moved[j])))] for i, j in pairs]
        tables = []
        for k in range(0, 105, 8):
            table = [0]
            for b in images[k:k + 8]:
                table += [x | b for x in table]
            tables.append(tuple(table))
        perms[g] = tuple(tables)
    return (bmask, clique, perms)

@functools.lru_cache(maxsize=300000)
def _s0_orbit(raw, group):
    _s0_need(_s0_uint(raw) and raw.bit_length() <= 105, 'invalid raw partition')
    perms = _s0_geometry()[2]
    result = {raw}
    for g in _s0_transformations(group):
        if g:
            v, image = (raw, 0)
            for table in perms[g]:
                image |= table[v & 255]
                v >>= 8
            result.add(image)
    return tuple(sorted(result))

def _s0_fold(hist, group):
    _s0_transformations(group)
    result = {}
    for raw, amount in hist.items():
        _s0_need(_s0_uint(amount) and amount > 0, 'invalid histogram mass')
        images = _s0_orbit(raw, group)
        if raw == images[0]:
            _s0_need(all((hist.get(t, 0) == amount for t in images)), 'asymmetric raw histogram')
            result[raw] = amount * len(images)
        else:
            _s0_need(hist.get(images[0], 0) == amount, 'asymmetric raw histogram')
    _s0_need(sum(result.values()) == sum(hist.values()), 'orbit mass loss')
    return result

def _s0_validate_law(law):
    w, h, switches, weights = law
    _s0_need(_s0_uint(w) and _s0_uint(h) and (1 <= w <= 5) and (1 <= h <= 4), 'invalid rectangle dimensions')
    _s0_need(_s0_uint(switches) and switches.bit_length() <= (w - 1) * (h - 1), 'invalid switch mask')
    _s0_need(isinstance(weights, dict) and weights, 'empty rectangle law')
    for (m, s), a in weights.items():
        _s0_need(_s0_uint(m) and m.bit_length() <= w * h, 'invalid occupancy mask')
        _s0_need(_s0_uint(s) and s & ~_s0_alternating(m, w, switches) == 0, 'invalid joint switch state')
        _s0_need(_s0_uint(a) and a > 0, 'non-positive state weight')

def _s0_check_coverage(offsets):
    interior = set()
    for ox, oy in offsets:
        for x in range(10):
            for y in range(8):
                if (x - ox) % 5 in (1, 2, 3) and (y - oy) % 4 in (1, 2):
                    interior.add((x, y))
    _s0_need(len(interior) == 80, 'incomplete interior coverage')

def _s0_torus(side):
    p, d, offsets, graphs, laws, layouts, groups = side
    _s0_check_coverage(offsets)
    n = len(offsets)
    _s0_need(_s0_uint(p) and _s0_uint(d) and (d > 0) and (p <= d), 'invalid endpoint')
    _s0_need(math.gcd(p, d) == 1, 'unreduced endpoint')
    _s0_need(n > 0, 'empty schedule')
    _s0_need(len(graphs) == n + 1 and len(layouts) == n + 1 and (len(groups) == n), 'stage continuity failure')
    _s0_need(not layouts[0] and (not layouts[-1]), 'invalid endpoint layout')
    empty, full = ((0, 0), (_s0_FULL, _s0_FULL))
    _s0_need(graphs[0] == empty and graphs[-1] == full, 'incorrect endpoint graph')
    for graph in graphs:
        _s0_need(len(graph) == 2 and all((_s0_uint(x) and x <= _s0_FULL for x in graph)), 'invalid periodic graph')
    for law in laws:
        _s0_validate_law(law)
    for g in groups:
        _s0_need(g in ('ID', 'D2', 'FY', 'ROT180'), 'forbidden stage symmetry')
    used = set()
    persistent = (1 << 80) - 1
    placements = []
    for i, (ox, oy) in enumerate(offsets):
        _s0_need(_s0_uint(ox) and ox < 5 and _s0_uint(oy) and (oy < 4), 'invalid offset')
        tiles = [None] * 80
        boundary = 0
        for by in (0, 4):
            for bx in (0, 5):
                for y in range(4):
                    for x in range(5):
                        a = (ox + bx + x) % 10 + 10 * ((oy + by + y) % 8)
                        _s0_need(tiles[a] is None, 'overlapping torus tiles')
                        tiles[a] = (bx, by)
                        if x in (0, 4) or y in (0, 3):
                            boundary |= 1 << a
        _s0_need(all((t is not None for t in tiles)), 'incomplete torus cover')
        persistent &= boundary
        for y in range(8):
            for x in range(10):
                a = x + 10 * y
                b = (x + 1) % 10 + 10 * y
                c = x + 10 * ((y + 1) % 8)
                e = (x + 1) % 10 + 10 * ((y + 1) % 8)
                face = 1 << x % 5 + 5 * (y % 4)
                for k, u, v in ((0, a, e), (1, b, c)):
                    if tiles[u] != tiles[v]:
                        _s0_need(not (graphs[i][k] ^ graphs[i + 1][k]) & face, 'torus seam mismatch')
        pair = []
        for j in (i, i + 1):
            if j in (0, n):
                pair.append(None)
                continue
            cover = 0
            owned = 0
            specs = []
            signature = []
            for x, y, k in layouts[j]:
                _s0_need(_s0_uint(x) and x < 5 and _s0_uint(y) and (y < 4) and _s0_uint(k) and (k < len(laws)), 'invalid law placement')
                used.add(k)
                w, h, switches, weights = laws[k]
                ax, ay = ((x - ox) % 5, (y - oy) % 4)
                _s0_need(ax + w <= 5 and ay + h <= 4, 'rectangle crosses seam')
                for b in range(h):
                    for a in range(w):
                        bit = 1 << ax + a + 5 * (ay + b)
                        _s0_need(not cover & bit, 'overlapping rectangle sites')
                        cover |= bit
                for q in _s0_bits(switches):
                    sx = (x + q % (w - 1)) % 5
                    sy = (y + divmod(q, w - 1)[0]) % 4
                    f = 1 << sx + 5 * sy
                    _s0_need(not f & (owned | graphs[j][0] | graphs[j][1]), 'owned-square overlap')
                    owned |= f
                specs.append((ax, ay, k))
                for bx in (0, 5):
                    for by in (0, 4):
                        signature.append(((ox + bx + ax) % 10, (oy + by + ay) % 8, k))
            _s0_need(cover == _s0_FULL, 'incomplete law layout')
            signature.sort()
            if j == i:
                _s0_need(signature == placements[j - 1][2], 'stage continuity failure')
            pair.append(tuple(sorted(specs)))
            if j == i + 1:
                next_signature = signature
        placements.append((pair[0], pair[1], next_signature if i + 1 < n else ()))
    _s0_need(not persistent, 'incomplete interior coverage')
    _s0_need(used == set(range(len(laws))), 'unused rectangle law')
    return placements

@functools.lru_cache(maxsize=128)
def _s0_adjacency(graph, offset, extra):
    ox, oy = offset
    adj = [0] * 20

    def edge(a, b):
        adj[a] |= 1 << b
        adj[b] |= 1 << a
    for i in range(20):
        y, x = divmod(i, 5)
        if x < 4:
            edge(i, i + 1)
        if y < 3:
            edge(i, i + 5)
        if x < 4 and y < 3:
            face = 1 << (x + ox) % 5 + 5 * ((y + oy) % 4)
            local = 1 << x + 4 * y
            if graph[0] & face or extra & local:
                edge(i, i + 6)
            if graph[1] & face or extra & local:
                edge(i + 1, i + 5)
    return tuple(adj)

def _s0_rectangle_rows(ax, ay, law):
    w, h, switches, weights = law
    pos = [ax + x + 5 * (ay + y) for y in range(h) for x in range(w)]
    mapped = [0]
    for i in pos:
        mapped += [m | 1 << i for m in mapped]
    face = [1 << ax + x + 4 * (ay + y) for y in range(h - 1) for x in range(w - 1)]
    return [(mapped[m], sum((face[q] for q in _s0_bits(s))), amount) for (m, s), amount in weights.items()]

def _s0_powers(base, count):
    result = [1]
    for _ in range(count):
        result.append(result[-1] * base)
    return result

def _s0_iid_rows(p, d, shift):
    if not p:
        return [(0, 0, 1)]
    if p == d:
        return [(1023 << shift, 0, 1)]
    occupied = _s0_powers(p, 10)
    vacant = _s0_powers(d - p, 10)
    masses = [occupied[k] * vacant[10 - k] for k in range(11)]
    return [(m << shift, 0, masses[m.bit_count()]) for m in range(1024)]

@functools.lru_cache(maxsize=1)
def _s0_planar_tables():
    boundary = tuple((i for i in range(20) if divmod(i, 5)[1] in (0, 4) or divmod(i, 5)[0] in (0, 3)))
    pairs = tuple(((i, j) for i in boundary for j in boundary if i <= j))
    feat = {pr: 1 << k for k, pr in enumerate(pairs)}
    pbit = tuple((tuple((feat[boundary[a], boundary[b]] if b >= a else 0 for b in range(14))) for a in range(14)))
    padj = tuple((tuple((b for b, sb in enumerate(boundary) if a != b and abs(divmod(sa, 5)[1] - divmod(sb, 5)[1]) + abs(divmod(sa, 5)[0] - divmod(sb, 5)[0]) == 1)) for a, sa in enumerate(boundary)))
    return (boundary, pbit, padj)
_s0_PLANS = {'S8': (('', '12'), ('', '12'), ('', '03'), ('1', '3'), ('2', '0'), ('3', '4'), ('0', '4'), ('4', '')), 'S12': (('', '12'), ('', '12'), ('', '03'), ('', '0'), ('1', ''), ('2', ''), ('', '3'), ('', '4'), ('', '4'), ('3', ''), ('0', ''), ('4', '')), 'S16': (('', '1'), ('', '1'), ('', '2'), ('', '2'), ('', '0'), ('1', ''), ('', '3'), ('', ''), ('', '0'), ('', '4'), ('', '3'), ('2', ''), ('', '4'), ('3', ''), ('0', ''), ('4', ''))}
_s0_CHIRAL = ('S12_chiral_ea_eb', 'S16_chiral_ea_eb', 'S20_fb_chiral_ea_eb', 'S16_fb_from_S12', 'S12_c1_ea_eb', 'S12_c1_4_6')

def _s0_chiral_plan(name):
    a, b, c, d = ((0, 0), (0, 2), (2, 2), (2, 0))
    rot = 'ROT180'
    rows = []

    def add(origin, layout, sym, faces=(), directions=(0, 1)):
        change = sum((1 << i for i in faces))
        rows.append((origin, layout, sym, tuple((change if k in directions else 0 for k in (0, 1)))))
    wings = name in (_s0_CHIRAL[2], _s0_CHIRAL[3])
    if wings:
        add(c, 'V32', 'ID')
        add(b, 'H', 'ID')
    for faces in ((0, 13), (3, 10)):
        add(a, 'H', rot, faces, (0,))
        add(b, 'H', rot, faces, (1,))
    for origin, mid, end, faces in ((a, 'H', 'V23', (5, 8)), (d, 'V32', 'H', (4, 9, 14)), (c, 'V32', 'V32', (15, 18, 19)), (b, 'H', 'H', (1, 2, 11, 12))):
        if name in (_s0_CHIRAL[0], _s0_CHIRAL[3], _s0_CHIRAL[4], _s0_CHIRAL[5]):
            add(origin, end, 'ID' if name == _s0_CHIRAL[4] or (name == _s0_CHIRAL[5] and origin in (a, c)) else 'FY', faces)
        else:
            add(origin, mid, rot if origin == a else 'ID', faces, (0,))
            add(origin, end, rot if origin == b else 'ID', faces, (1,))
    for origin, faces in ((a, (6, 7)), (b, (16, 17))):
        add(origin, 'H', rot, faces, (0,))
        add(origin, 'H' if wings or origin == a else 'iid', rot, faces, (1,))
    if wings:
        add(a, 'V23', 'ID')
        add(d, 'iid', 'ID')
    return rows

def _s0_chiral_schedule(name):
    rows = _s0_chiral_plan(name)
    offsets = [r[0] for r in rows]
    groups = [r[2] for r in rows]
    specs, layouts, graphs = ([], [()], [(0, 0)])
    active = (0, 0)
    last_visit = {}
    for i, ((ox, oy), layout, group, edit) in enumerate(rows):
        _s0_need(not any((x & y for x, y in zip(active, edit))), 'repeated diagonal')
        for f in _s0_bits(edit[0] | edit[1]):
            y, x = divmod(f, 5)
            _s0_need((x - ox) % 5 < 4 and (y - oy) % 4 < 3, 'nominal seam edit')
        following = tuple((x | y for x, y in zip(active, edit)))
        for x in (1, 2, 3):
            for y in (1, 2):
                last_visit[(ox + x) % 5, (oy + y) % 4] = following[0] & following[1]
        for g in _s0_transformations(group):
            for mask in (active, following):
                for k in (0, 1):
                    moved = 0
                    for f in _s0_bits(mask[k]):
                        y, x = divmod(f, 5)
                        if g & 1:
                            x = 2 * ox + 3 - x
                        if g & 2:
                            y = 2 * oy + 2 - y
                        moved |= 1 << x % 5 + 5 * (y % 4)
                    _s0_need(moved == mask[k ^ (g in (1, 2))], 'asymmetric diagonal graph')
        active = following
        if layout == 'iid':
            _s0_need(i == len(rows) - 1 and active == (_s0_FULL, _s0_FULL), 'incomplete diagonal schedule')
            graphs.append(active)
            layouts.append(())
            break
        ops = set(_s0_transformations(group)) | set(_s0_transformations(groups[i + 1]))
        if layout == 'H':
            rects = [(ox, y, 5, 2) for y in (0, 2)]
            op = int(len(ops) > 2)
        else:
            cut = {'V23': 2, 'V32': 3}[layout]
            rects = sorted([(ox, oy, cut, 4), ((ox + cut) % 5, oy, 5 - cut, 4)], key=lambda r: r[2])
            op = 2 if 2 in ops else 0
        owned = 0
        places = []
        for j, (x, y, w, h) in enumerate(rects):
            mask = 0
            for bit in range((w - 1) * (h - 1)):
                dy, dx = divmod(bit, w - 1)
                f = 1 << (x + dx) % 5 + 5 * ((y + dy) % 4)
                if f & active[0] & active[1]:
                    owned |= f
                    mask |= 1 << bit
            places.append((x, y, 2 * i + j))
            if layout == 'H' and len(ops) > 1:
                if j:
                    _s0_need(mask == _s0_move_mask(specs[-1][4], 4, 1, 3 if 3 in ops else 2), 'bad mirror')
                    continue
                label = 'H'
            else:
                label = 'H' + str(y) if layout == 'H' else 'V' + str(w)
            _s0_need(_s0_move_mask(mask, w - 1, h - 1, op) == mask, 'asymmetric switches')
            specs.append((i, label, w, h, mask, op))
        layouts.append(tuple(places))
        graphs.append(tuple((g & ~owned for g in active)))
    _s0_need(len(last_visit) == 20, 'incomplete period')
    for (x, y), matching in last_visit.items():
        for dx in (-1, 0):
            for dy in (-1, 0):
                _s0_need(matching & 1 << (x + dx) % 5 + 5 * ((y + dy) % 4), 'last interior gap')
    return (specs, offsets, graphs, layouts, groups)

def _s0_schedule(name, *options):
    if name in _s0_CHIRAL:
        _s0_need(not options, 'unexpected chiral options')
        return _s0_chiral_schedule(name)
    _s0_need(len(options) == 2 and all((_s0_uint(v) for v in options)), 'bad square recipe')
    return _s0_square_schedule(name, *options)

def _s0_square_schedule(name, horizontal, vertical):
    _s0_need(horizontal in (0, 1) and vertical in (0, 12, 63), 'invalid law symmetry or switches')
    ht = {'S14_h4_t2_tail': (4, 2), 'S16_h4_t4_tail': (4, 4), 'S16_h6_t2_tail': (6, 2), 'S18_h6_t4_tail': (6, 4)}
    if name in ht:
        head, tail = ht[name]
        plan = (('', ''),) * head + _s0_PLANS['S8'] + (('', ''),) * tail
        offsets = [(0, (k & 1) << 1) for k in range(head + 4)]
        offsets += [(2, 2 - ((k & 1) << 1)) for k in range(4 + tail)]
    else:
        tail = {'S10_tail': 2, 'S12_tail': 4, 'S14_tail': 6, 'S16_tail': 8, 'S18_tail': 10, 'S20_tail': 12}.get(name, 0)
        plan = _s0_PLANS['S8' if tail else name]
        half = len(plan) >> 1
        offsets = [(0, (k & 1) << 1) for k in range(half)]
        offsets += [(2, 2 - ((k & 1) << 1)) for k in range(half + tail)]
        plan += (('', ''),) * tail
    graphs = [(0, 0)]
    layouts = [()]
    specs = []
    active = 0
    for k, ((ox, oy), (even, odd)) in enumerate(zip(offsets, plan, strict=True)):
        change = sum((1 << int(x) + 5 * y for x in even for y in (0, 2)))
        change |= sum((1 << int(x) + 5 * ((oy + 1) % 4) for x in odd))
        _s0_need(not active & change, 'repeated square switch')
        active |= change
        owned = 0
        layout = []
        if k + 1 < len(plan):
            if ox == offsets[k + 1][0]:
                blocks = ((ox, 0, 'H', 5, 2, 15, horizontal),)
            else:
                blocks = ((0, oy, 'V2', 2, 4, 7, 2), (2, oy, 'V3', 3, 4, vertical, 2))
            for x, y, label, w, h, mask, op in blocks:
                specs.append((k, label, w, h, mask, op))
                for by in (0, 2) if label == 'H' else (y,):
                    layout.append((x, by, 2 * (len(layouts) - 1) + len(layout)))
                    for bit in _s0_bits(mask):
                        dy, dx = divmod(bit, w - 1)
                        owned |= 1 << (x + dx) % 5 + 5 * ((by + dy) % 4)
        fixed = active & ~owned
        graphs.append((fixed, fixed))
        layouts.append(tuple(layout))
    _s0_need(active == _s0_FULL, 'incomplete square schedule')
    groups = []
    for k, (ox, oy) in enumerate(offsets):
        candidates = ('D2', 'FY', 'ROT180', 'ID') if horizontal else ('ROT180', 'ID')
        if any((row and row[0][0] != row[1][0] for row in layouts[k:k + 2])):
            candidates = ('FY', 'ID') if horizontal else ('ID',)
        local = [sum((1 << x + 4 * y for x in range(4) for y in range(3) if a & 1 << (ox + x) % 5 + 5 * ((oy + y) % 4))) for a, b in graphs[k:k + 2]]
        groups.append(next((g for g in candidates if all((_s0_move_mask(m, 4, 3, op) == m for op in _s0_transformations(g) for m in local)))))
    return (specs, offsets, graphs, layouts, groups)

@functools.cache
def _s0_orbit_table(w, h, mask, op):
    group = {0: 'ID', 1: 'FX', 2: 'FY'}[op]
    rows = []
    for m, s in _s0_states(w, h, mask):
        row = _s0_state_orbit(m, s, w, h, group)
        if row[0] == (m, s):
            rows.append(row)
    return rows

def _s0_build_side(p, d, q, recipe, vectors):
    _s0_need(_s0_uint(q) and q > 0, 'invalid Q')
    specs, offsets, graphs, layouts, groups = _s0_schedule(*recipe)
    laws = []
    for spec, vector in zip(specs, vectors, strict=True):
        slot, label, w, h, mask, op = spec
        weights = {}
        for row, value in zip(_s0_orbit_table(w, h, mask, op), vector, strict=True):
            _s0_need(_s0_uint(value), 'invalid weight')
            if value:
                for state in row:
                    weights[state] = value
        _s0_need(sum(weights.values()) == q, 'law normalization failure')
        laws.append((w, h, mask, weights))
        if label == 'H':
            if recipe[0] in _s0_CHIRAL:
                flip = 3 if 'ROT180' in groups[slot:slot + 2] else 2
            else:
                flip = 2 if op else 3
            mirror = {(_s0_move_mask(m, w, h, flip), _s0_move_mask(s, w - 1, h - 1, flip)): v for (m, s), v in weights.items()}
            laws.append((w, h, _s0_move_mask(mask, w - 1, h - 1, flip), mirror))
    return (p, d, offsets, graphs, laws, layouts, groups)

def _s0_half_patterns(rows, area, graph, offset):
    """Group half tiles by the connected components on their interface."""
    boundary, clique, _ = _s0_geometry()
    fixed = _s0_adjacency(graph, offset, 0)
    interface = sum((1 << i for i in _s0_bits(area) if fixed[i] & ~area))
    patterns = {}
    for remaining, switches, weight in rows:
        adj = _s0_adjacency(graph, offset, switches) if switches else fixed
        internal = 0
        contacts = []
        while remaining:
            todo = remaining & -remaining
            component = 0
            while todo:
                b = todo & -todo
                component |= b
                remaining ^= b
                todo = todo ^ b | adj[b.bit_length() - 1] & remaining
            if component & interface:
                contacts.append((component & interface, component & boundary))
            else:
                internal |= clique[component & boundary]
        contacts.sort()
        group = tuple((i for i, b in contacts))
        key = (internal, tuple((b for i, b in contacts)))
        table = patterns.setdefault(group, {})
        table[key] = table.get(key, 0) + weight
    return patterns

def _s0_join_rows(pattern, rows, components, clique):
    out = {}
    ports_mask = sum(pattern)
    for (raw, boundary), mass in rows.items():
        shared = []
        for component in components:
            mask = 0
            for j, ports in enumerate(pattern):
                if component & ports:
                    mask |= boundary[j]
            if component & ports_mask == component:
                raw |= clique[mask]
            elif component & ports_mask:
                shared.append(mask)
        key = (raw, tuple(shared))
        out[key] = out.get(key, 0) + mass
    return [(r, s, a) for (r, s), a in out.items()]

def _s0_histogram(graph, offset, specs, laws, p, d, q):
    if specs is None:
        halves = [(_s0_iid_rows(p, d, i), 1023 << i) for i in (0, 10)]
        expected = _s0_powers(d, 20)[-1]
    else:
        halves = []
        for x, y, k in specs:
            w, h, mask, weights = laws[k]
            area = sum((1 << x + a + 5 * (y + b) for a in range(w) for b in range(h)))
            halves.append((_s0_rectangle_rows(x, y, laws[k]), area))
        expected = q * q
    left, right = (_s0_half_patterns(rows, area, graph, offset) for rows, area in halves)
    _, clique, _ = _s0_geometry()
    adj = _s0_adjacency(graph, offset, 0)
    hist = {}
    for a, rows_a in left.items():
        across = [functools.reduce(int.__or__, (adj[i] for i in _s0_bits(m)), 0) for m in a]
        for b, rows_b in right.items():
            components = list(b)
            for m, neighbors in zip(a, across):
                merged = m
                for c in components.copy():
                    if c & neighbors & halves[1][1]:
                        components.remove(c)
                        merged |= c
                components.append(merged)
            aa = _s0_join_rows(a, rows_a, components, clique)
            bb = _s0_join_rows(b, rows_b, components, clique)
            for u, s, x in aa:
                for v, t, y in bb:
                    raw = u | v
                    for j in range(len(s)):
                        raw |= clique[s[j] | t[j]]
                    hist[raw] = hist.get(raw, 0) + x * y
    _s0_need(sum(hist.values()) == expected, 'product normalization failure')
    return hist

def _s0_planar_moves_row(r, clique, boundary, pbit, padj, index, u):
    open_s = [a for a in range(14) if r & pbit[a][a]]
    closed_s = [a for a in range(14) if not r & pbit[a][a]]
    comp_of = [-1] * 14
    comps = []
    for a in open_s:
        if comp_of[a] >= 0:
            continue
        cid = len(comps)
        cm = 1 << boundary[a]
        comp_of[a] = cid
        pa = pbit[a]
        for b in open_s:
            if b > a and comp_of[b] < 0 and r & pa[b]:
                cm |= 1 << boundary[b]
                comp_of[b] = cid
        comps.append(cm)
    seen = set()
    ordered = []

    def push(raw_next):
        v = index.get(raw_next)
        if v is not None and v != u and (v not in seen):
            seen.add(v)
            ordered.append(v)
    openings = []
    for a in closed_s:
        bit_a = 1 << boundary[a]
        cm = bit_a
        for nb in padj[a]:
            if comp_of[nb] >= 0:
                cm |= comps[comp_of[nb]]
        openings.append(cm)
        if cm != bit_a:
            push(r | clique[cm])
        push(r | pbit[a][a])
    nc = len(comps)
    for i in range(nc):
        ci = comps[i]
        for j in range(i + 1, nc):
            push(r | clique[ci | comps[j]])
    for cm in openings:
        if r | clique[cm] in index:
            continue
        for ci in comps:
            push(r | clique[cm | ci])
    return ordered

def _s0_audit_flow(adj_fwd, bal, out):
    """Independent exact conservation audit of transient flow map `out`."""
    residue = list(bal)
    for u, row in enumerate(out):
        if not row:
            continue
        nbrs = set(adj_fwd[u])
        for v, amount in row.items():
            if v not in nbrs or type(amount) is not int or amount <= 0:
                raise ValueError('invalid residual flow arc')
            residue[u] -= amount
            residue[v] += amount
    if any(residue):
        raise ValueError('exact flow conservation failure')

def _s0_exact_transport_scaled(n, adj_fwd, bal, scale_shift=5, two_hop=True, return_state=False, verify_flow=True, rebfs_cadence=6):
    """Exact arbitrary-precision integer max-flow on directed poset (n, adj_fwd, bal).

    RECOMMENDED ENTRY POINT FOR 4x5 PACKERS: pass the full poset adjacency list directly
    (zero Tier-1 subgraph build needed) for 3.2x-12.6x speedup over Wave 22 2-tier Dinic!

    Arguments:
        n: number of poset vertices (0..n-1).
        adj_fwd: list of length n where adj_fwd[u] lists out-neighbors v (directed arc u -> v).
        bal: list of length n of exact Python ints with sum(bal) == 0.
             Positive bal[u] = supply from source S; negative bal[u] = demand to sink T.
        scale_shift: bit-shift for 2-level threshold scaling (default 5; 0 disables scaling).
        two_hop: enable 2-hop greedy pre-drain after 1-hop greedy pre-drain.
        return_state: if True, returns (rem, state) for incremental edge continuation.
        verify_flow: if True and rem == 0, runs independent audit_flow() check.
        rebfs_cadence: source waves per global reverse BFS (six for the lower laws).

    Returns:
        rem (int): exact unrouted supply (0 iff exact zero-deficit dominance holds).
    """
    sup = [b if b > 0 else 0 for b in bal]
    dem = [-b if b < 0 else 0 for b in bal]
    tot_sup = sum(sup)
    tot_dem = sum(dem)
    if tot_sup != tot_dem:
        raise ValueError('unbalanced stage: sum(bal) != 0')
    if tot_sup == 0:
        if verify_flow:
            _s0_audit_flow(adj_fwd, bal, [{} for _ in range(n)])
        if return_state:
            return (0, None)
        return 0
    fwd = [list(row) for row in adj_fwd] if return_state else adj_fwd
    out = [{} for _ in range(n)]
    drained = 0
    for u in range(n):
        su = sup[u]
        if not su:
            continue
        ou = out[u]
        for v in fwd[u]:
            dv = dem[v]
            if dv:
                d = su if su < dv else dv
                su -= d
                dem[v] = dv - d
                drained += d
                ou[v] = ou.get(v, 0) + d
                if not su:
                    break
        sup[u] = su
    if two_hop and drained < tot_sup:
        dem_adj = [None] * n
        for w in range(n):
            row = fwd[w]
            if row:
                for v in row:
                    if dem[v]:
                        dem_adj[w] = row
                        break
        for u in range(n):
            su = sup[u]
            if not su:
                continue
            ou = out[u]
            for w in fwd[u]:
                wrow = dem_adj[w]
                if wrow is None:
                    continue
                ow = out[w]
                for v in wrow:
                    dv = dem[v]
                    if dv:
                        d = su if su < dv else dv
                        su -= d
                        dem[v] = dv - d
                        drained += d
                        ou[w] = ou.get(w, 0) + d
                        ow[v] = ow.get(v, 0) + d
                        if not su:
                            break
                if not su:
                    break
            sup[u] = su
    rem = tot_sup - drained
    if rem == 0:
        if verify_flow:
            _s0_audit_flow(fwd, bal, out)
        if return_state:
            return (0, None)
        return 0
    back = [[] for _ in range(n)]
    for u, row in enumerate(fwd):
        for v in row:
            back[v].append(u)
    rev = [{} for _ in range(n)]
    for u, ou in enumerate(out):
        if ou:
            for v, amount in ou.items():
                rev[v][u] = amount
    state = [fwd, back, rev, out, sup, dem, rem, list(bal)]
    rem = _s0__run_isap_transport_core(state, scale_shift, rebfs_cadence)
    if rem == 0 and verify_flow:
        _s0_audit_flow(fwd, state[7], out)
    if return_state:
        return (rem, state)
    return rem

def _s0_residual_reachable_cut(state):
    """Return boolean list `in_s` of vertices reachable from active sources in residual graph."""
    if state is None or state[6] == 0:
        return []
    fwd, _back, rev, _out, sup, _dem, _rem, _bal = state
    n = len(sup)
    in_s = [False] * n
    q = [u for u in range(n) if sup[u]]
    for u in q:
        in_s[u] = True
    q_append = q.append
    for u in q:
        for v in fwd[u]:
            if not in_s[v]:
                in_s[v] = True
                q_append(v)
        ru = rev[u]
        if ru:
            for v in ru:
                if not in_s[v]:
                    in_s[v] = True
                    q_append(v)
    return in_s

def _s0_continue_transport_with_extra_edges(state, extra_adj_fwd, scale_shift=5, verify_flow=True, rebfs_cadence=6):
    """Append extra directed arcs onto live residual state and resume exact ISAP-Dinic."""
    if state is None or state[6] == 0:
        return 0
    fwd, back, _rev, out, _sup, _dem, _rem, bal = state
    added = 0
    for u, row in enumerate(extra_adj_fwd):
        if not row:
            continue
        fwd[u].extend(row)
        for v in row:
            back[v].append(u)
        added += len(row)
    if added == 0:
        return state[6]
    rem = _s0__run_isap_transport_core(state, scale_shift, rebfs_cadence)
    if rem == 0 and verify_flow:
        _s0_audit_flow(fwd, bal, out)
    return rem

def _s0__run_isap_transport_core(state, scale_shift, rebfs_cadence=6):
    """Local-bound Reverse-BFS + incremental ISAP gap-relabeling exact bigint flow solver."""
    fwd, back, rev, out, sup, dem, rem, _bal = state
    n = len(sup)
    sys.setrecursionlimit(max(sys.getrecursionlimit(), n + 2048))
    sources = [u for u in range(n) if sup[u]]
    sinks = [u for u in range(n) if dem[u]]
    if not sources or not sinks:
        state[6] = rem
        return rem
    max_s = max(sup)
    delta = max(1, max_s >> scale_shift) if scale_shift else 1
    loops = 0
    while rem:
        level = [n] * n
        queue = [u for u in sinks if dem[u] >= delta]
        for u in queue:
            level[u] = 0
        count = [0] * (n + 1)
        q_append = queue.append
        for v in queue:
            lv = level[v]
            count[lv] += 1
            k = lv + 1
            for u in back[v]:
                if level[u] == n:
                    level[u] = k
                    q_append(u)
            ov = out[v]
            if ov:
                for u, c in ov.items():
                    if c >= delta and level[u] == n:
                        level[u] = k
                        q_append(u)
        cur = [None] * n
        gbox = [n]

        def dfs(u, pushed, _fwd=fwd, _rev=rev, _out=out, _dem=dem, _lvl=level, _cnt=count, _cur=cur, _gbox=gbox, _n=n, _delta=delta):
            rank = _lvl[u]
            if not rank:
                du = _dem[u]
                take = pushed if pushed < du else du
                du -= take
                _dem[u] = du
                if du >= _delta:
                    return take
                total = take
            else:
                todo = _cur[u]
                if todo is None:
                    target = rank - 1
                    todo = [v for v in _fwd[u] if _lvl[v] == target]
                    ru = _rev[u]
                    if ru:
                        for v, c in ru.items():
                            if _lvl[v] == target and c >= _delta:
                                todo.append(v)
                    _cur[u] = todo
                total = 0
                ru = _rev[u]
                ou = _out[u]
                while todo and rank < _gbox[0]:
                    v = todo[-1]
                    if _lvl[v] < rank:
                        cap = ru.get(v) if ru else None
                        take = dfs(v, cap if cap and cap < pushed else pushed)
                        if take:
                            if cap:
                                if cap == take:
                                    del ru[v], _out[v][u]
                                else:
                                    rc = cap - take
                                    ru[v] = rc
                                    _out[v][u] = rc
                            else:
                                nv = ou.get(v, 0) + take
                                ou[v] = nv
                                _rev[v][u] = nv
                            total += take
                            pushed -= take
                            if not pushed:
                                if cap and cap - take < _delta:
                                    todo.pop()
                                return total
                    todo.pop()
            cr = _cnt[rank] - 1
            _cnt[rank] = cr
            gap = _gbox[0]
            if not cr and rank < gap:
                gap = rank
                _gbox[0] = gap
            low = (gap if gap < rank + 1 else rank + 1) if total else gap
            for v in _fwd[u]:
                lv = _lvl[v]
                if lv < low:
                    low = lv
            ru = _rev[u]
            if ru:
                for v, c in ru.items():
                    if c >= _delta:
                        lv = _lvl[v]
                        if lv < low:
                            low = lv
            nl = low + 1
            if nl > _n:
                nl = _n
            _lvl[u] = nl
            _cnt[nl] += 1
            _cur[u] = None
            return total
        active = [u for u in sources if sup[u] >= delta and level[u] < gbox[0]]
        startloops = loops
        while active and loops - startloops < rebfs_cadence:
            loops += 1
            gap = gbox[0]
            depth = min((level[u] for u in active))
            if depth >= gap:
                break
            for u in active:
                if level[u] == depth and depth < gbox[0]:
                    take = dfs(u, sup[u])
                    if take:
                        sup[u] -= take
                        rem -= take
            gap = gbox[0]
            active = [u for u in active if sup[u] >= delta and level[u] < gap]
        del dfs
        if active:
            continue
        if delta == 1:
            break
        delta = 1
    state[6] = rem
    return rem

def _s0_exact_transport_2tier(n, tier1_adj, tier2_builder, bal, scale_shift=5, two_hop=True, verify_flow=True, direct_full=True):
    """Drop-in exact arbitrary-precision ISAP-Dinic solver for 2-tier callers.

    When `direct_full=True` (default in v2), requests the full Tier-2 delta once via
    `tier2_builder(None)` (or 0-arg fallback), merges into the full poset graph directly,
    and solves in a single pass -- avoiding Tier-1 detour pollution and double edge builds
    for 3.2x-12.6x speedup on 4x5 stages!
    """
    if direct_full:
        try:
            full_extra = tier2_builder(None)
        except TypeError:
            full_extra = None
        if full_extra is not None:
            merged = []
            for u in range(n):
                row = list(tier1_adj[u])
                ex = full_extra[u]
                if ex:
                    row.extend(ex)
                merged.append(row)
            rem = _s0_exact_transport_scaled(n, merged, bal, scale_shift=scale_shift, two_hop=two_hop, return_state=False, verify_flow=verify_flow)
            return (rem, 2)
    rem, state = _s0_exact_transport_scaled(n, tier1_adj, bal, scale_shift=scale_shift, two_hop=two_hop, return_state=True, verify_flow=verify_flow)
    if rem == 0:
        return (0, 1)
    in_s = _s0_residual_reachable_cut(state)
    try:
        extra_adj = tier2_builder(in_s)
    except TypeError:
        extra_adj = tier2_builder()
    rem2 = _s0_continue_transport_with_extra_edges(state, extra_adj, scale_shift=scale_shift, verify_flow=verify_flow)
    if rem2 == 0:
        return (0, 2)
    try:
        full_extra = tier2_builder(None)
    except TypeError:
        return (rem2, 2)
    fwd = state[0]
    rem_adj = []
    for u in range(n):
        have = set(fwd[u])
        rem_adj.append([v for v in full_extra[u] if v not in have])
    rem3 = _s0_continue_transport_with_extra_edges(state, rem_adj, scale_shift=scale_shift, verify_flow=verify_flow)
    return (rem3, 3)

def _s0_fast_selftest_4x5():
    """Sub-millisecond built-in positive and negative unit tests for Catch C44 standalone --selftest."""
    big = (1 << 280) + 1234567890123456789
    if _s0_exact_transport_scaled(3, [[1], [2], []], [big, 0, -big], verify_flow=True) != 0:
        raise AssertionError('fast_selftest positive chain failed')
    if _s0_exact_transport_scaled(4, [[1, 2], [3], [1], []], [10, 5, -5, -10], two_hop=False, verify_flow=True) != 0:
        raise AssertionError('fast_selftest positive reroute failed')

    def t2_builder(in_s=None):
        if in_s is None:
            return [[], [2], []]
        return [[], [2] if in_s[1] and (not in_s[2]) else [], []]
    rem3, tier3 = _s0_exact_transport_2tier(3, [[1], [], []], t2_builder, [7, 0, -7], verify_flow=True)
    if rem3 != 0 or tier3 != 2:
        raise AssertionError('fast_selftest 2-tier direct merge failed')
    if _s0_exact_transport_scaled(3, [[1], [], []], [9, -4, -5], verify_flow=True) != 5:
        raise AssertionError('fast_selftest negative deficit mismatch')
    try:
        _s0_exact_transport_scaled(2, [[1], []], [3, -2], verify_flow=True)
    except ValueError:
        pass
    else:
        raise AssertionError('fast_selftest unbalanced stage accepted')
    try:
        _s0_audit_flow([[1], []], [1, -1], [{}, {0: 1}])
    except ValueError:
        pass
    else:
        raise AssertionError('fast_selftest illegal arc accepted')
    return True

def _s0_prove_stage(left, right, group):
    keys = sorted(left.keys() | right.keys())
    n = len(keys)
    a, b = (sum(left.values()), sum(right.values()))
    _s0_need(a > 0 and b > 0, 'empty marginal')
    common = math.gcd(a, b)
    a, b = (divmod(a, common)[0], divmod(b, common)[0])
    bal = [left.get(k, 0) * b - right.get(k, 0) * a for k in keys]
    images = [_s0_orbit(k, group) for k in keys]
    index = {v: u for u, row in enumerate(images) for v in row}
    tables = (_s0_geometry()[1], *_s0_planar_tables(), index)

    def checked(adj):
        for u, row in enumerate(adj):
            weak = keys[u]
            rank = weak.bit_count()
            for v in row:
                _s0_need(_s0_uint(v) and v < n and (rank < keys[v].bit_count()), 'invalid poset arc')
                for strong in images[v]:
                    if weak & strong == weak:
                        break
                else:
                    raise ValueError('non-dominating 105-bit arc')
    full_adj = [_s0_planar_moves_row(k, *tables, u) for u, k in enumerate(keys)]
    incoming = bytearray(n)
    for row in full_adj:
        for v in row:
            incoming[v] = 1
    for u, k in enumerate(keys):
        if not incoming[u] and k:
            for v, row in enumerate(images):
                if v != u and any((t & k == t for t in row)):
                    full_adj[v].append(u)
        if not full_adj[u] and k != (1 << 105) - 1:
            for v, row in enumerate(images):
                if v != u and any((t & k == k for t in row)):
                    full_adj[u].append(v)
                    incoming[v] = 1
    checked(full_adj)
    del index, tables, images
    rem = _s0_exact_transport_scaled(n, full_adj, bal, scale_shift=5, two_hop=True, verify_flow=True)
    del full_adj
    _s0_need(rem == 0, 'positive deficit ' + str(rem))

def _s0_interval_for(p, d):
    return [str(p) + chr(47) + str(d), '1' + chr(47) + '1']

def _s0_prepare(p, d, q, recipe, vectors):
    side = _s0_build_side(p, d, q, recipe, vectors)
    placements = _s0_torus(side)
    count = int(recipe[0].split('_')[0][1:])
    _s0_need(len(placements) == count, 'wrong stage count')
    return (side, placements)

def _s0_verify(p, d, q, recipe, vectors):
    side, placements = _s0_prepare(p, d, q, recipe, vectors)
    _, _, offsets, graphs, laws, layouts, groups = side
    for i, (left, right, _) in enumerate(placements):
        group = groups[i]
        h0 = _s0_fold(_s0_histogram(graphs[i], offsets[i], left, laws, p, d, q), group)
        h1 = _s0_fold(_s0_histogram(graphs[i + 1], offsets[i], right, laws, d - p, d, q), group)
        _s0_prove_stage(h0, h1, group)
        print('stage', i + 1, group, 'deficit 0', file=sys.stderr, flush=True)
    return _s0_interval_for(p, d)
_s0_ALPHABET = bytes((c for c in range(32, 127) if c not in (34, 39, 47, 92)))

def _s0_decode91(data):
    _s0_need(data and len(data) % 16 == 0, 'bad base91 length')
    digits = {c: i for i, c in enumerate(_s0_ALPHABET)}
    out = bytearray()
    for i in range(0, len(data), 16):
        z = 0
        for c in data[i:i + 16]:
            _s0_need(c in digits, 'invalid base91 digit')
            z = z * 91 + digits[c]
        _s0_need(z.bit_length() <= 104, 'base91 overflow')
        out.extend(z.to_bytes(13, 'big'))
    return out

def _s0_unpack(q, recipe, data):
    _s0_need(_s0_uint(q) and q > 0 and isinstance(recipe, tuple) and (type(data) is bytes), 'invalid payload')
    size = q.bit_length() + 7 >> 3
    specs = _s0_schedule(*recipe)[0]
    expected = size * sum((len(_s0_orbit_table(*spec[2:])) for spec in specs))
    stream = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=1 << 25)
    raw = stream.decompress(_s0_decode91(data), max_length=expected + 1)
    _s0_need(stream.eof, 'truncated or oversized weight stream')
    pad = stream.unused_data
    _s0_need(len(pad) < 13 and (not any(pad)), 'noncanonical base91 padding')
    _s0_need(len(raw) == expected, 'wrong weight count')
    vectors = []
    pos = 0
    for spec in specs:
        vector = []
        for row in _s0_orbit_table(*spec[2:]):
            vector.append(int.from_bytes(raw[pos:pos + size], 'little'))
            pos += size
        vectors.append(vector)
    _s0_need(pos == len(raw), 'wrong weight count')
    return vectors

def _s0_fingerprint(p, d, q, recipe, data):
    return hashlib.sha256(repr((p, d, q, recipe, data)).encode('ascii')).hexdigest()
_s0_P = 2941
_s0_D = 5000
_s0_Q = 500000000
_s0_RECIPE = ('S12_c1_4_6',)
_s0_DIGEST = 'ea99edf691639c7c5f271fc197def8982daa53057f7cd4420144fb1cbffecf82'
_s0_DATA = b'vU^%$pyZuNw%AcJ. $o(djn<nLgy_Wy~<~SPfv<0bScUK$h>e]9Tj<Vk&(oY]<#f_:K(pjWdYv+}&`xSvGr6yj@Cm%=K3s[y<nyk&L`u@tB57AU7=GZ0~=8&O2uG<KwTn#sfyi53pimWPY~1oe=9;fmU^~D{WHAzFS(xsaa3s[8H_g9[s+{7|@[#7P;y$oUWnZX+p1Sh|}Ij9QbId_hl6} <=^ VLB6R`)H4;#6&Jv{:n{uK^D@p]1}GGRoZj5Ln!y=|Y7J`&6]xXJ7T:[?9OQAuk$q7XO}#;`%W8lj?%hr#?D.w#$zn@UW,~}61*yl[oCBzP2)[-KOkm(i?0mn+#_l+nQwO;9mLD#q>R+NER>v~`A~MZhTrX}_|!=Ev+pFEv3]ULm)FmH(A&P(4bQu|o~u1st5$kLx-Qm9Lxk_6`ILHZRZ;ZXJk.$lP?VQuQ_+OR3Rq=?h#Ub.O_[<grzevE`Jp;y4XHr=yj(FFPJN7I_FtYGjB>,n&OKKQU4ZXnf0vG]&C2Om{^xU5?b^woD`xkX#p]~^w;M+A;UAx6MuB6SpEG:GdeBE7@1IF]zQlvs|4BD+gs95Z#-3LyokNFg~8K,]7;,P2la.s<Y)XP3v8p=,hIDH~bXZEOCp2+C)C-NI=A<I!9JKc3uW>O#d9[}WX]-FPn&czyy,$HOPbTCEC7yCjI-~9-U#J1;AryHke~RWcaLse@=pr6UeLZj|{PY7;9(6&,$:S+MZ#m!<ZFH=6RUocR)J&uBr)-M_3=Z88K+0y1kd4a{MaQ-!vZAW?cAF(6R|Y{dr?YosR:tfp~{#.}$#oJ;{]B8e{N4FeAdRQX2o=P=p 9;_=@5zf@y;{UgJVRQR: #|oqof0+Bi 8sG,<ki7Snx7h&@9;.HDm8{W1dBmMdUX`?KX#[Efm|gG*@O3aL7k=Kt-wV<G;1+,0(YY*|XV1x.cT2ZWAiF53d{qiP3E`E.G|,=J<$%Z9qiC5$qV:>4WFrje370n9_okpVxbam<+l= ?mQaXNvLMZivs]L+hQd:R}ULZ!fLt;trv^.:0kUu3UT$O5o=C`n4sEs98J#>j5w+|DuKfd7EM7#C!,&-L`?}w^^p+X&8ZTd<#OXr0<bYC`GXysK!#e#;XruQ{q0c52Ejsm1LRNiaAMC!yQqWMNP18h]lxk!-9M=1UB`p=jq9L}]?x<C_>LJglk0o$}38{T*34U8)eIBq_dmZ6V;a,Q?GSyLH&+!V}:6XKkYbg5^7eQ<k^`q~pGt~D+hB13R+~`@N5&J4|(hTHA,)e,4w-=H86dvg%;H7jWu%hCh$%!PN <3}oG;ZHoIIS~<`fu2)`l,=wO)1|RxtniTO0C%pcP5TqBO!JT.2InZFe.qUu_%-GXR[m o Pw!_-P#?:[J$il4;jTot34)9p3kW=un.3[_0dT,Z>tcIyPb[yJp^xipQI~n1R~_a6gy-#r.~3Gv.o&GSJhu!maNaGjk`sPb.2>4g==Uu5uK^xPkX9$P^fk~Dp,0DnUir.C2e2Y>o_FAG<iyVj)k]Z@^bYg3n3:hg@mC:ZiSjwo{pXaE`F(aqDT3?Ww{Zpw;yO^yA<qPb9(1Z{Nk8,&7Nj?_*%dmNjQpj)EW803I;Kpq*HYkd6oT#^XaloES_I>LA|N4wiZk_uc&Tjjdh*pgW%k+~>5HB)yy^X@;+a|C&a *8NT{IP(QMGPR:z EnNQNG8D*|j KE!Kh}#?OV8heQs]d>@-eE]o4{lB`@KHF0QuDxAqYgY6JO-U)rG}wr*Jmx;J]R9U_^+!u4,~7NcmBLOd_sc;n*]:dR9?L|;!}n<KsgIfe#dJ4;AHp!xjO:s|yRavSnlrW@&tB&mMlqj<JL R)#:(F.* ZxPk7yR.9&O~sFy01a;Cf.C4<OWeb-~SqTFousfO><UpT;LyX]AnArqgd~tiX5@Irk`h:Y`?Y6,zht#BXvx4cs1ig=HI>mUhuEMH{B #?2&rtV,Sv^a?6h.*>moVM*UT6}c99Q,I1gIJs(}mc^ln7VGVslXn0g-SC.[H<w`-wq}nP 8fe<y]Rc$CUURA>aAMc.D&gpX` }lmfe=yLag GWJTq_t2#C%~rj67iZ`F57nfNq>*xF+1dk6<=0O2R`cmH(ZgI^|~?N0hNVZgeGDWZ yf96Wb1FU0IP5kN9*o_T3{=VyAbv?EWn80b7.Ar)@YM<(h8W4s|s9,sjoyQI-+xb?.|y03+I@;+BsP{xNP[7=4aWiGOPwKAa7]=.~Vq~WPhRtF#I6)G40O<v1W=b2.prp`HdaQ2q7U#y0^(+Ve|V?,jyrR)$]WGRAR)7lrr2xyXp8&XDo,]bMc|m,[d~mf>JSr_1.fXLXMvravwU267OL)zcf9c{WT)J>gJw(!to}WW8b`ZLnHZ$yvDXLN#@8ECQ&).?ms@o*,Qmg=]+-)*+y#$X{r,TuV=CbI>Ecx8q[&Q$jojf0&Xr;rs)MH8Q}.<g`{SJGRBn5sQzrIcl2v!u!hDg4vI0{M@0h_2U7X5ujw7c3*d@[OQbEv,~dRx97W<!{lG!Iv5J-W-L|Xj8ZJ$Btynv<=(iI-)^?{c}d#O;(qJ}l;.E`oM%}@4(={sck#NX;1Zd%t:zO`i$OBT4781WF7#=;zN&|b>$M._>o^#(qOS?UbDdf2#czQqzC]sn,gJ5iGR,anl6>:$vC6c <wYV%^`+o,E|d1o2*tMa[R&Hx#PP91=om(2F~dX,.y wlo<8),p~ux~(J~iY?#6srjU|JZ!thENWFfdyM?WEXZ=Y5XXvv)sn:BJ^w.oYX3x]8:*Z4+QpNOnmi@P)rLt2OUBNLVf{}Q2Q.Oi0=Tz*I3WD_3mOtN<[pFLM!4t LQh6%af3G5}f[5&ygcHym>OG}=oDv+,abE5!{^eRMEj,DJgJGj|ERFils,?t!;8]IcG(s`RoF6>5wSWY~DG7!Xx?N1_p6kPGP#0BVMAXg|P{ZFG~^eNc~Yd)aa kdP5Jp$hG&)yXwUH){V<lQ97p7:3#;D|2G,l)WPONGBfWynP5X|$,8#x(71gmO3m#p1HX5(qRUJV`jztH`n2{a+qVshvWK^x2jnC=H9$?i.DzyeqIF~JPj+mxUTmm4;DosI>.2<bJfb`>lnqO8`MbG)u.4+2z(7B8Znepq$MGd*SDGe?B0:}O92FVs&64_Bc%77YkCvU7F wxG[hCcZCcLceseN(iND{eOHM^rzPBBj^rH3bHO2K(qHg1Q &|-=1oe*s5HrHa$D5_{mS+BK(m[5vP[gc%V~+2pBN3>6kU[cG5t3peYn>Yy&NtG-$Q>|~R4CKb[[XpuU_8{6$bln*ZzC*EkChrf(oG{~Qix<6FEd(P8HbHvd#Vq,Y_aEYP5:]GK#}tTB@e%S*|GXGhAO&?V+WH?97~p1iv9.{:R=%P+W`ojp4QxO`wF~MyG9r;Q-WOs4dMErWm.^*7VAAC5[5y|TIiF2:FK2RDsb3$xT#ud9uTuAgv?@>{%zNrp8C~gNr7%NhH<Qd$Z3o Qx|>__vBUYmj^J5p!a(,9>bEEM_ppj3*gVKhR=4MA.1O*Eju`2[>z1;n61ik3O)CtQ4mxR98btNTUO]@uXiK}V6MF)0cZPfy72vpo2lAH7y#_e#wT4$~Q,CVkB%T5Ih1. 7rM;#Ms-Z2QH16^6d6UM78-`<K;@_P&Qh; {wE1n&;X^BH6O<7%$]ggJ~VXfA+)K:ViHxW2(@QY!M)j%5(LrmvnOrjq J~nEgigO8XenHZpUK|=v50t`_ 7D!D:5l4Sg@FSqh*BS[>StdkQ@1=ppL_wvPN8)z>V[Wk|ui_[Uqs(]:Kcy<q:dV3.FSv(EsS1c_SJM?dr^AViJ6?5&J;pt<v^V>`iRuHzX~,vy,F<P{ N(<Z9{{tAk%{eOi]W,(kG75=TpYX I)wMC%FC^I#Tpmg6PI$u%;b4[^5>-#O}B.98ec;^tDP)@2]4.~mDnw?|Dh!aiLO$P`Ag.Fp9)>VB V?>G;od7Yl(d.&Tt0+5~B-d<;KRC:Pc5?OJ4Ajyov.RIRd3*7o<oJ.W[H^G]w5R|txFVD%t5yUng:glGbcp%*E`f1qa-:GH>%_Ieb6]G1zff~rwWQ8|5VKNMn@Q=AuP[m<}dE[Pgb=E*?=p!o wS[y#2BW^yVWG%F.W9F,RO>T2t#m;(;P<Q{Xu`w.77wB%FzO=L0V_XMpr}W5FwnQ~mGdh#oV9|69I3ymkr4nnt~hMnfT^o4pPR9+P]Co,1O^ 53M5mJAl;~lRAJCf4i^w0bJ0o3![+XSxl37rz=d8q#3TINU:V>a_iftkOA2[^&oJd% eL)0?aQuj0pV)iS{RDegJ[Mf?<t.z{,f3N`Q=Z!>9CE<og]8%oF^9LaKZChSiSqsSI4>J;R$JMiT_}7c@acoI*.w:yio;t3._p&dpRc+6xBph~VQ8rsl)[Yt1EDRPP(yY;a%aHy(kNDXVDYVPW>qG99F*WF>Q7*g~u02!W&VNomoBpfWE M4]pGI_%a!ls:9Xa,oIK`~z_)tKdYt^kA||Tsd6-(=B;k5u?0(p8Nyvt6MKQ9+g<$8,1V_8x~@;ZF*_&Ny &{<W*>F.5rjqv{gh4<7ix<2u;KdoT{b%Plu&=(no7KzUpPvt3sEIdBs.}fcQ?axU-Blf) U2XV5opOcw:N<JO!]hXgKJ#=GDK4`MLnPu=${HwN#1@3cXM#[d*GwW]3bmlPn{Kku%moCMDQI`gzl4M:6$OQlD#oNP4}ie)hKnCcp<Sq@+`dycX_Zov8gAwex.uBW;92kEwCJiXNR*K|J^qLIL;dqP0b4(C+.~K~mEKl(6<,.u`Nw;:6ax$Ot+^Wl0&+!8I]$V{g3J.Vdkex6CEXwV)5O.(%HthVxe6h@lvH<=8;v{skj*mI.@Y{.T!r,,EdQKxyk4<%2B4mqOky4<@w9rm_ }kZFFNY;9r5=F}77td0epaFa[H-^G2Qw[HQ=b[wUp3>xF;;1#Ty&0 E&`wPg b@2O!XEdIWW:%gw(<j-E[,h[o{Jpc#x}r($rG8VQAa+YBboccNSteqSf?XUQe)p:Yzd0_;hCj2d[:dM)SL~WN)S+KBfyzX6k)@oBS0pXQeU,9dj%N&AI%`[1Ta)h:U{jN]^=,0%d1=$r?fSI):F<_jKgp0rJ^;jqv#i*Y&`Ncdvo]vDq:ST0;aZ?N5<1n7?v|yTcz2CN-#22f@b,]Sr=!cI7$#F9Cgi RKt<Um6_Yk?*rS0th`7+m)p5(N~}}7_&yS8nQ;3GE4-MX=:NuoW9*&qR6mkirI!&i(Y;1S:mP>b]rMCxt6-=^<5KFOwT$W8j%miI 1XGh1:^R,zA^JR`Sdg@EqKU46&C{P}:|MOgLo!p_Tfm@0dnnKWU0D{m,]:2p?kx?p7yOjynL,JByt.JF? <H0i5g{Dzez[]%t{)IH{B@z*G?~Rk[-(R!#{fe3=TP|~BOqY6>ojq_V_mQPKDfug.8v(_Pv;Q6_.ke04z]%~8}}>#jELCr:TS?s#@[~s]2nhFwGUd@S=3;@xpzMW?ri2jQIV>bOWv%:Ibjjpx+h~y_CJ8)N8QR|ftQ!(I+;$!t<6Jx;*.0Sjl2B+)pTeM= im%Pl#I+BHY}-7*DP%7mHS`tia9cG=1=;Pb6JWv7zzsgn_5m^Kuk x3d=mU:k2G={3qiSPlLlIHK?aK9%DL>F3B++xJq1{8w(Qg7#yhA w1`I3k#PmI_ri!9lMD9aN9_NY*y]u@F[Mt%VbbVg([dhbrz.2` @R0DWht-Wwv|0rd``{[d0sXTL*qwM^+)Mqb1[0juW!Pr!W?=%@j*v~bFYM[Dn0cIkY),P*Q`&y[%^?1[!]| L=&^i cy$s^UKI!8E>F=m*j]Gr1ApMG4 %^1M3vHYjP,.EEVQ(V,Un:P,-PeZ-cyn>C*%{*PA=0vb~Qgy _6[c_Fjkw>PVt>}E*zp7{)T8@35+S7GH@m;~E(MUO>kgX&#w3!]0}v!!;VrfhO1=h30HxbcM`.+A=fcz*W|ixI0G 7 `zg)yE(^:m*^Lt%]JW1jNtGNfJ,X(5WqiXk~ MXxm{]k^yqh0yF~LjIXgcJu(3H-L5lx]f^ |2w=a]D3yL[XnoN>D9pE(VXR?c_gu2A1l)hFaj<KU,@FfD_v.{[H%jzS7>7n*?[u,&w0+K&nT5z<BhJu&O6< ?ChgIP-3hV(,z1[mXj(6 6gL$g9Zm0nfoynwoBN8%soan{KR|OheHKl^R6KX9aNpds1ClDQK9ABFpPk3HA,_-yqvhZ<.eosDF7,6!=kKS^kDbHzABl(UiScTeK|<i<6O!e y#;X|$3Nm.f][WXt;A:LQLj%c6>YA9kJnk@UP]#6*?;m}A`B|,ymp>D?u6 C+F7V5{SKy&[RFM3v?o<kW(+61PI?N:*uM-iUa~ 6}7:Z]Xn[wh|Bfw$&Ai=5k%G Q%>M[uZlDXZ4oU:$&P#+(1<NRC,9G?|F*P[g~hoSan0H{]x|(fUBx^NqE#R+CkP;sEL}tyBs;f)N*,aH;C#&412ctw+GH|(TIfX1xE!~AhC+ch1M.TI.)>gUS>AAYKLazR<ped.N.e^)CPlIhB<G.GgzV[{I<>#BSB6f^f 2{Z})v)@J]RmAlkn_|;H[|p=GSB35z+]z|uD*Em0Z{F`K%FA&#c0-VDrxj9Y,w^*^<H9=W$sONdyl%uYlS^.o+1$RRbjLW`i!NTX%^BL~l?g$1C!b)(-g$zD7f`iKH=V~zDx.$Gc${y:oXxNG!nwQ0.{.9CVA=v3N73gX<!Sn<qaa,9We3`}VYih!)#l|<#d07uTn~6v Jjdtn%=Lc82sFcZl1@FsV#,.42xYM15Oc^<pFm]2JnkfRZSiriyO-$)f@mj9w>3;C~kAzf?RITWOn6N7FvP+@6yk(=9Giy07EsAiHE,e58,*^9%zo_M=t f>s`I2*pLY6@JpaT%]MuJ]L}G=|tR>&gCLf06$S_:kb,sac0Mj&+x_^ }PyB#SPb8`YC,lYpRKJstEhZ*^nfj6V,hou%hcC@RhVJS*hkL;IA6X3qdA9cbq#tP3S*xC4^Y{gG)n9gyuf1=8(>&;G*1gY},(V2kK^6*<?E*nu|rza6eb7zv@gGs+S(Vp;eiMpcixudpb4@a@er|xCd4:H D+!lHk83;SwSX&sWyrN*N6+3!MkPHr-cA$l*#<zn7~7VpeeZU@Zl?V&m&Yq)roMVxu{$@QVbxuL#x~b7C4~PQynO;o, 6enMZFySBe*!jGsM_q5I%>]d7B2mj_#,EKEfv2Wxc?05kv{1iSI9oafl%)kYneNa1FkSZ]vID[nT:NS)EfW]&kg9(k*W?e29Wvh4lNjoP9,XHPtcSOG>@=PAq.*gLj_#Pp|M+oi)K60a1$_Q_tBsmvgl{$W*8&,yCk2TH,z^[K7Nz@h,wrOlV>Mt&RD(c#kTYx9N!XB;*R,8ky#BVZmOoqd#2OJ;g6vPP3bfqK>Z<L}xM,!Y bF3O%Zh2ns5&e=DycrK{,9P7@S~1@{fs^:8x~Y2i43BwIi$CKg+2--maAg!;Wyy^;83fMzuTGCwD$-6ws+G>A|n2:x3@PJJpxy*nTT|C*i!U~L=wyI8IX!{2f}7[Lh3T9n$eEH,Yj2`Qo:oF#Re)iVIB}1hVEIsw-SP2q.G1I;I|g}KpaZL2EY+]mD(G%~;`e2 9gEev}igx&U5neK1 ~j8xS9@=V7.xQ?0?eb2NsJ=93V37zz;ZjnSv8:;ut8}$hE(n]F#wm1>2{7,Q`~_&9TSL.{g@M+o9<f7)O{4wDcZ`+X0XG{MRt2QI[,?:CHEgvlAJ+Q,Ja%5Fg,.7gyaBy-QoJZ4^LD9VevYHI=xMplw+@glasm];w<W;BEXcdMMX9OhH@ix$us6XkVrHLU2Jebh>VuKS6LzeA|`O^I5f]do`tF~7+-bP`U,f!Y3=5ltJnQ.y-uW$&uPfai7{*7dp,dseOe{-)G5R2A&Pj]=CkN++PkV:ie?_uXuS(>w6Q09R)0sv *x^s{c9xp7Ha5nbJZ-u$]!Un.+w-f+TDQP0nBqqa2azOsB+m!8eXm)m^3hFDYbb|4#o&)IU;60+)R4Ddc._y{mgD]toT^2Ibqetkyx*?;F&Y?V~X3j=t,-%yW*O&jl;7hYa$t2?3Tr=d__jEXO?jT;hdV$Wbc=Vuf8n+uabX_;4on5}a6O>h[k$.10{==d`tygp+MHtmW*ng[JE:d}nsgT:52=2Pdj%nxW9n`:UJ0NJxuH*DbeVuH2zzpm0(8V N-0Ip`m=_bdsQ!-7*ob:qWLsmSe-7W?{{a$w(12aKa07}.(JSC(Ri~P*I5k9_v`Ai*39} ro7@R@P+>VkwCO(UU-%mS}&*7}[P[pV<O^. |c*GM:9]@BAtyh*Z&Q{:W3VfXF>@*k,gBJ07$b|x9Q0yL8s>1?YKB(T6AQjToJt0#DxS&{%%Bo40pJ?>%5_o@$uKhJE0(n9<:3(=QgrC~?+3h=5-}2ge$s>Z0M*<&AwzHNZOhU3yFJ-f>^(V5qR@o5A0z~kRhu7&8E%}7%,^P>QigJ0A_L+-bV@D*Bxy`@Q@a];y5mIcWIOGiiX#e7qibxVf)n0q6ouxtO:;>O2XpdZRfoA?jw+:U7Z.|Q(o)W:n|I|zDas(C1TuhH+S;IV%<];#`~?rTyRaQM$:MHwtt;:.H+wEXxkq7@@[6Yz~fHkMm.Jts7Sl%N5PmXU[]i?i#{Z>fi8B0d^%rDmS$!O=uXhx(N3yrr-O9r_K*cYW`Cu&zBW}D>}|Qbgnol8g9IA7OIsx*vq!Ax{xg<:!3p@Tk,W-..P`*~4?uP:N;ED2p[-!w5@ZG[`?aO0:j=|y3F5l#C4U_]TB:ArK:X+h7f-rG%c+&XQ`#gkC],Qfp-zu{~DVuL^pe8Bs*;c>2*HBZY@{pj+8B<e3Ty-afXtvEUKkm9Wwz}f*=[I!jJ=3}HQzA=Q)9AT[Jo ipG$c}9T +N_jjwke2O=jAY4v5Mr]-qX9iTjk#-JyM,==B~_e.]kt4mQqxif4=~@C)t^M2_04s_f[qu:$*G}B7| 3Q}1D2 9EGfeDez[b^Z8}C@glv!&UNC1fCQc}:LoW^+j`>{lP{CCG,vb<[&!bx+;8;L[Z$v@kkO=E3xGB&*abqtm^GBU0;-,`G&[CA>A+nufe#Fr<O#Qp@lV*x]pfYNi`POq{_GNtD}3~mejxW 9c8ydxTzi7vu(eM:Emn5b>^Fl@aW?ui3FG2]Mng#-4|~P_no_x6tDH]8|hb,<hwq`K2|,_>5?NaX3TMn_yL30J9w_&e7[~p.K k<L<::^y*fEs<)^{P`^_!G2yV|sZj}japY>7r@^PVK]t&:UOd6jvCNszN[p-Uj! D$<w!L<:N:K%m#g}bzq-+6[_ryYI%^7es^p&bCt|mcc,1JDh]xt%tVlOd#p@<ADlAjC{79p2k9.GSu$(QFPDV(8|o:Jl<$CbHOxiC*{<^s%[)_0}_{3Q$#8Cr}mgpE)xmXI[>j2jEl!FAj(,+I7OQwS1upQqTPwT@%BnovQ_cSTMqgbnn 3?>>j`25ZO[6ZVRH(1M4KAwrsFY2]+8=6svl:C[*1ycmkl>}NdcCJQaEKt0r_&J@I:Fgh8|g]?QCp`@=u)Z@q9=WnJI~aK t((1dZC-irN{x#yOvHN,nn2fd&NqcHoVHu8KP8}655Zg*>E(M)Oya^]O||6.;4B 4@: .0.%+fcb_U}SiLx%-GYwbTO9rYIlj: v8ir8#encr(*HwGB$Ndb]BsluLO&Y&A]!ilk-S<vEFm5msuf48PoXT)K;J)(d!*83q-:i]6z:Gmx5;m<7EvZ?UGm[z&w,DDxTB4Z!^sjc0$ni_&~vC(K,Icip4h-RcK1 $OHB]cHhcsEHf^W4f#54Jw7$@Z#ZPCY...m4]wbo,xWiI-p:{C{)A5=mAk=M=8y(]659J Rk=h3. X!0RebP?8vORHs-GjkBG~reL$Hx0}iP2:jrV^0qy<Osrg:7UcOF8`e~}p0Rw9,C>8v>bP.(KLR_<9,lI8c_+o!4h)_#K8d?Zgbl&7cskuM{CT O$Jhng0| ]aH7YvRa,I|?4w=A_+tlbj3Sni)MSnx a_dWX7lTgNx{?d]  +D*.fmVoJTZ8`EEyTfU=z Z(tMpMBThhm3:n=fF#{I4N?6=>fU*{Lpkb0L7dUU6f8>8vvM j:W+#)~&==wz:B~d+[{YM HKn:Prnt>O8OM$p9A8Eh]>[w$mx=hncC=YZ6?B7,XA o!F[E_;2#G M%wpQDw4l&ih:xH98OZk^&6D-=AA^&v ?l(q`C:GRsS(kpiY<!4BnB3Vcn`<~N93og[.E6z+ZMpanFHY%1wu^wP>6%Of$DIgchV!glp1sDz(KIjGxBhE5]#M1tQMGd<9Va)t*7>diKrMLY sE4iIeTq7w*=fLGrtY?9&+|ulwYg;z{W8!%INAVAaeZO}773JW!+%54o&,3u9i*<4HLjoS_r}N#UI>[h^2f^4Et*!=5JVB9;4J}cS&RDHL<E~m3hUh8Di`Gswndh)1J n&i<YP;SRp})0A&aTJ^S4&M-]yMvn9*}gM+Y2 >HW6stMj#4>H|2agI^7$1uFTp3ydAAa~m{vl]Vd6u1)|3R)c$C;CiQ.{Y}xwe[5,hH3d6L7T`)UW).pzd&0BeDgk4FJ}8 Jp[Oq_Ha[-4@r?}|Hb )MWF1M`4$?F*eJBg=Sr?{NDE%>07@%_JV2-mq>qLmiJ.WNU@n1$Z|gcPpf!jU8%&5=8]e-|0(6C*W% n23>QW0ss^>CH+9H0MID&Q2;9N5Tf7!t}1S{Q|q6OjJzHQ<7Z4+L&8~fr+);`_8C!tvV`N:DQdtvOcd;r)~j8o&1j(vt].p!FT#4`h}!*; (tdWs}FWwU#%e@ssk{&:EMe&eg*OGK#eOziZAzd6d^y1HN;BvQPg`@+`W4Y_tdGbX::C^,8N:bSPGu<Rp#*>Qac1j7qdUaJ+Un0j)N9eB?*^bDJ4?A7pWDPmaH2U,uI:sb-h`]o+&9.-zY$RxHC8OU#}npsJJ)bY{.L3AD`_]DNlL% )bltSbZJ2>3^d{oTo1x;<z6k@|r:2Qd3g7FM.I@InGFVeSv40CQUnr+dKt<jJ9+gAr@!6$H8!a*vRYNJrW#EgR5Et|lbRx:AbG3Z#~>tc$bSux{qkR?~$zjA`N?0[U.s_ha,f^iZ~Q<dlp4+l*jZ2+%`LXy:Pz8dK`43eri[>*;v&vi}<zx}VQB&^gjK{zYJ[n*<-o?Mj_8:@. Qq;XwS#Nb<cz*?0VJk?hOJ+Gkjj[&M7bH=$I1$=@HuDX&|]{IHTXjU<+[,.54%xc}zV;je*or0IkV~*03YMr}#<EtU[Ey1HI1[g9<@?9DH0XY.SwdL#7I+H%X}`qR|q]-QFcu3_R.JggwP3s=Iv,ss^CdS!o0ianN: iiTnaJZ#[I(H}B6rhc8~XX`B!v7cR By1l :5%_OzzE;T^D5d 8D)`i>j+:|I$UsZnR4q2BBzf966D)VlTnEf5.cvo7ry]|wfm&uhyd3LUhO}B7_[<k8EC-+qs{LJ`j#&vPY;)A:FTEH5|pbf-6+(KKeRT^PE[ilC7r7)n~,w7qXh~{7t A+$:z^gT$(NfTjG &{E#Ju4^Z=^I[4TieE:`*ls`eBFDf+UzAvM+W&t u{ad u}_scZwZl,EQND0)ZOz@%@7~s^y9hmeo%LW$<@yWu9%ULBWj&W[9jbK(rjMD^SAX?,-YQ&sV)r:^Wd%.k;+<OQXL2C]m5Qu=*$:I~+O} aj?}*fD:7t-(D,#v wY5<^py!!eCJr$5P@tkbLn%[U1?sSxkl8a9vDj;Br=Bq$XvLGtA>j$HkE=#Xw=5 oh30*nif4NR-e0,2NW36Yq~a`^4c5F{&f6{1+A4ZyY,}iQPFB>uDfflG&id:RZ7>zeG}sSo+sAGV=^.@)3KHzp3k&o* DB(XRl8Ja8FD>#@d+fOBU4YXIW}{cr}=ARv2osR]%#rB;:D8rII2AuF7]g52Q]J_+ux]D!QB`DnT=s?8;<XX^>@];7B3(4KQf)tX~RqkG38,oJgAw,:Py<GLEh)y*9olZur7EH90Gy@{w1&cS5V.pZT_]NW$rHiRyq<7MToT$<R6Ds;<xs;*S!1<J-]zfL!=Z3Lp<Q_t1P^R3Wi&4=YNJX0A_iXSy+NBQ:#8D22,rBwH;69}qA+FOVf91YDOi_[CsM{7:Rbh,nW(K;V]ZK}y,Q NvdftvmZfzCqz3Z7o9h}8r(>-`q{S2Y!a@Yf-zf.7HJcLJuexxzC..LibOvG}h.NGD2b2wr*MJ9H!J5[salgwC G3t(s@K5P&6^|hU=59.[jlE&}QZTPQUh??#=spz$XHpI(1fq;(E_TeG?8AsfZ&X_+&fZZSvdD|~tGbJY)}yJ<a{5VC|*&V7X0< Y iO Sg+eK7b Qla]z-UWD0T^{RoOVV3c=LK0x5xk.BJ$Dp<Z0qk;7ebeun7>C4@6VQe7XdeND$44kNW?7Npvr}}vydvr5mh}]oV8k$?n;1<`1H)5|Y@)kC(ZE|,XJL9Qp$rN!,![0wgC`:)1W~0d?}fv$(GKkknlkL9j|:a=bzIw25-<a> |ON}OySnNCnw1r^{d5}g3H]3b#[q3WXf;YF30+0~M<T}C[~^.;}F-ePA@@X=z3$tzY}()E|wE[n4eEHT|j.R^|4ms9a}Px2ktQo-Y$3Gbpklrd%t .tCRx.MbS`Geb ;;bErVXHp8-f#Vc@}WGlbbq9<FO TeD;dzS8=b<tecC<aREG P[U?xfpC)ngAEC!D-049Ha3PD@20>,ycs%9<F:8p:K`_sP@M;|Zm5O1K%oC6Lr)^mGGDa^@3>u#|YyD6%&Fl19Zo5yAo4*>_ozEcAt;|n5BtJ*D!7HggJ^&S8j-oLd1HSCT$Z]X|2qz)jN+totxFWG(!0l]&v%QY~NuB;Y.T3W ),QVqNBd&i_]z*t&MS^1#;fWM}lSts_Z1wlM.(U(`STe%8qRz<W!Ucyf`Jjr^F2EFq#8?s-r<g6verGcsj]W4?(W*X$IJZ0sC!s(@L~pnCV:`s[UG$L0Aq|Prnk&Z-X4QS{t7+1QjB)Oop38u)0_~B)V#*#GU$@Bxhn8zy[Eo-.Y+Z5p!ayCRn?Et. vP@QK0wi4]Vn~GOQL]8r-o9Qdx9.Py+A<;NIo K~2jNIN<#=iF0d1@bHnUC`1giDZTU<~1&%<`MLMk*E3~u8@=9&UodU,aZ50n8wEQowDF+xhk&e:d;!YW&|*TmI~u?!xdr09m`qyePB)b7yr$vi!7Oa9K:>^Gf[mQd}]xDN4d.f6tjR9B7,1i^RYD(h}3.>C(7Y,^,J@A;)SJ)6?V8cEGrE.P,X`2$0y|_Rwro-uCup1P0$QHU6HeqT$qww#8%fU&?IC&ZV>SS4[(O)tSm?mz}b2F+XdL^1i5pqKGVg|=@tl*[|VW.+#-e|FY1d80^^qENhYlgxT6,zcEu[.oc|4v%BZa`6I]>V{R+338rM,;1JSyBi3gw;Nuj^F|oS9Rk5LAWH11BmIl9|!#:FCa=]LUJ3 >O2tIm#p!Ys!%kgl@RrpBna[NK}J^O[Mev08{L*Ze*_n3[-2;.g459App:HMF|AW8BQ:X72CU06+KH4a;4UyT@ztJ(fJi-hF9`S`Lvw-_$L=bv-&56g4v06_{1eO37ej].w7V{5jU,+_vrf8<idEG6cvyMzEMSfhQ(7l63FBDBiUxA`}9F%s{S)yA6^>>O^TE:@,r2BJ*r1nU5MXLIkHj(1G}Hb3lI<<v!M7YJ^Lm,$zIKu(aB|>Az38`mQ;i~rzFs,#62]vjB&x8`)u@A#>{YXS)co5(]0EvF+V1}T,;(yb1|lbce4LZF!i&G1)( Uj!5`fP:>+g;_:15mcGo,|*C;oPL=^8~^?!S:(f;wM+J(^H$witD.OJuZevcqYKY;MMO:I;HR9Y<0K&L,$d;:eMVz;tXK*E&^wJ[B6!J5Q=bao4aP)D}e+*^Yf})+~a~#]_`;np3xTI#V]kQ~O*EP+a(r>*]L(_TQlRf_ #6(vGj;:Forn~<]1*`|84lEoX.8wT[Rei=([[^y$L 6gK13B6OF+:KncZKUvgu{:jmecDj b4LWeulRjteS!(sDz^{GbYz7P0x mk_pFrI8xqr_UT-iZ)N9zC7^dqBJ8gK?y->s><p%@2`_6qIo J<hGbRzuRk 1)9BNw<kP*&*d#6[`~-fJM8Ea}TS ?j9I+q.*S$^+sFR}zXC( eR9 GJBY4wh(M58}Fu=ZKJRl05x&sc=5E(o7Z?pgrHf;!_N>d-k+qMm@e#:isJl8,Iz:CD=HVT%CgO[5-Ozt%O=StN]&)!Wf^Hck^-3xE#wv>3%WI]&,=2HhljS*)|0m:}Ks+5;C(.8VyF0zj{w-qTV8C{g#V2],#F-1:m2 CgQ%q~ykN2iqlY1tRq11&B]BFyVx8`[N{nzV:@?IVs}&l@G~YD;SW`j+e-?m7f.Xjfb#ttMoF=T#a8= CJPCN{76z[Wnnu?4^=VQS{!U1q&@sh?5q((~([}ZS4AZ9}&Y{H?<@rwO&[>LV>>7pCw[fPNY:4M|p`#S6IT)sH%?ZNaMR!B@e!KC#-UBr*J)l5*iWhUpvQ9y}O|>F,}YMR5q>.]3(sWNfE!-zy81]X94NmDN:kqa&~v+*N4vp-!iOz8<q:5}Nx:Scq`P-HzqDq h}AZulQC ,&#Ia,pyO7 >0]J.t)vAP[>0E.DI(!7zsSU&ytNNrl~G{3=pRFA7YXrS4-Mg;Och)jy-Rinj=e zVzQHLik0+)dchL3}YWweU`10&Pg{5@$WAb(>l!&:G*eOJ&:-gM!eCw-f?|>@|e#2#dN>C_=k^`Y;ilCZJ$r7[u?vQY`wo-VgU{pBhTaL~fH;,.RW:il|pjg=,t8%Te-a5D1ZZp$5}5^rjyoGcLbbrXaf1l+YNtltH~<QQUl#T_Qn:+ s$bju!!S-V^Y~|iH^%ZZ`I^-2dB?IH%w,Fm2e`U+W*G-Fs7 +FU$1hgGF5InM!l#K5z?Q??a}^,y96jrcAg8{o_*!K-<@q>nI#pT:u{6rDpA~6Z%C gX{M&vbJIV[Q@t(YS8PHDD?ikc<rvx@LII)$NDvU9I?gm<R#$mEVI?f>u0<Og<obHtOk5U@vc;WTjBv2po?_W%33UDb>tT8rlma(M>@L3)AH&<6icN63;1bFUg![[4w{3OpZ?X?NNR!!xx-_0TBGCczA|.<tV*} aC^C]w{hK|`OkTXaM#%#~L3)wL!,J)eQ&,3 I1feIk0 .ni^Vcw<$IDsB&WvD<>OMZzXQmFEg#Roj ENfrP#[y04Bq>A-Ajf0]&WMgcCFiHzA*e_RD0HVjVLGly&rVf[z[Oj%Faksb8y[tpJy5qIafXPEemXsaT:-LGg.7}wJn<My$P|ER^npHBnxk#>aHszbX}q2sAVsJ y`#>M,8%U8}mbzqtZf~mM`&z7f4@~ pUEX;Vg=6e+1ck#oft$^.z|kp^8LgD(h)F(JVSt6uLSm*<0few6^C8>,1D%lT:FlS%4zPDc|KP,C~;K]3VVN9H?<:jdE3q>6d&iwhp|O{JjoBw1E#MtQX`[cV HYqV[n>nSZfm0Szcb78q!OKdC4W-&8)0.uRw-XJX%3!2UOC_9u09s698m5g<E0(_R}>u~atG@#`vw#WG%d^@8# H%>?zE+^`dy*+T6S,,bs~_-^.BZBM@z(Y^!WU?=vb5C_}6Gf4*{G4Q1>G<%GA-TXh5O1bgr_GH-Jg[]Dnbwz>LJpHShFPJ;wf.i;8q?[;.x#%v}?f_:.r!^}!mBDN?: H)5:]&}u+jFX_,fXxy5GwCz>uv^-TOjLT`4_ia*wLR_5OD:!XhGTppu#dt<ajI[pisxw(C(4x7I-$yucL._A^Wtae0NO8UX4DPzhaj4LuMi&GX,D0:?RH@eclfq{M{>KAOpm5sn}R5{b:Wojf;1](AP(d*n;TZ1w-_&9c[_RekUEL{;^m2B&$@uvP!}X_((cV{|b%g~wHFQ&(p-!C|K+w4jh33$ji07K1Ex4(b%zWU^6%fqnXv_zW5tS|ak|Z{Mq4AX=)]Xs+W]Oh2by;Qi&meE-&384z.BFZ+i^&`9#_l$u&9w-`N1tTRsG$OmMD1!`jV3_l6U%oKOiy0h]$yzyuKvnJ#d]5Y28W,H3#Jbn4NK 03om1nqH!|{m@1[6%PQ}5?pc3j~j(2=VEqs#^^}H<n$BCvW6@z0J7jIT2S@m#anh$TF}_P~!:IeyKcV~6@}O rfq?$N.#2s!X.ZNN0N&-li!aW5ip=yINPaCb?lUabO0.p%#8:+C]{`1s+Ry>%##36>g_CRSV!I>Y+SM=!sIgGO1]16lO )v6wAL t~f;5+I[cd6&_|`S:KHM$8bs@9O~IQaFHK L9!|U^TJ}$$0J9&;TDOYr7@vWh5;MwL]&:MyTW^*>Z0{FzQW0m:NR3xEO~o>;ZQ}_6`Vk-_eq^#5cz6~q&cs[cSX(Tn]_rAybIkv,Ze!c^L9LghEU-!#46<)V{1M3(iz,R{knWzAyc}` Wr(-hOto@,R0_nKwmq-Nt>L]q@O,b~B O^+Hm@6K=5|j;[lXg=IG;n}FjkcEG>PV0Hq^sw:_rXv*}72mDke&i?ST?MW kuFo^ R+1[d%>AzrTeWr2z|r.9{!iw~(}Z3m*>:]K08?Fb5|w%iT~|ZB:&3QQw1w`D(NYhaS_`^$I}gtUf4aWYG2sGow]Bdp`5H;>rBp0tm$>9xwWqmGt5>YC1EVbKI#HPI{%cZ(O3|:;Inkqw(R(o%BO9?g<>@`o(Ybi&{m<0Knu|[uD^}S!<[{ZtYs93uyeVyanH$r,bU#A!j?,eSz5Q9Cow$s(o<6BzV7&x7,Nr4 u4R[BtL1. CcSC1wV?dI8|&>cH&SMLBp$?i(]4Hg<lQ,m}YA|KxPg(v`k1M[HWkv,4.B>l|Kx@~1nC#3,zlF?hhxfi$o>=$k3+F0@7?{z~Rj<u2gf)jM)QYf>1ERWIe3RVl>zwq*M9&Z]neaGXc`hNy}__|?XlnH,))AEH5~_s*cdB8gxz[.whm98UxMkTngg[4D4MpcOug-Tcy.A_&kB}1yz!u5Qv#Ju#GvP:}z7_Kn%mGEBjiW(*kK4^_TD#Iyd>9bZLKY)`]( Igk6-w_)`l`RHhL<R<qOMl.Leh[T{BHTFPvo|jRdNbSLd]fR{rY]3gLTVRteHZ#fNjH(3&g{dr~Qp(AMx- s~OBZ3]zdYhwn^OZJjg0;x{M#toUA)[zODb4N66P`Z<tB[#]WYwDA6cSwZX>V1K1Ig9:O}*EmfiL^|g$lFQK=77cWR|>5#LoEM7U8-*9]O~R1?!.}N8r*a592K.API$LryiTu+7tyiSR;W4T=WcEi2IR-`LN(+6p03+cF]9*i$lX2sI5SEy{MP5rlMjf<-na7$!o[,3&3J2T3~TdDs}^+r.nGb%@hefzw.lNe+tmOK^SCVX7haPL z`U3@)HPh:bDCxz@`{`-$KS3I7`:R=sv0EZmb40_%@cUD.G!ML%>x~?2kp{?J.!94<;~jvm-=K9rhrnM#H%Jy!1g;_rdBCxv6L#Kgk,Ura6NPNdp^o#6*G0sKp=hhFPMv_-={#~vGK6]4T2YM TC4zrn.!KD,oKmqUr^CwIvuHN,R8@ZQlNUVx^$wX50*bRm^j{80=vW7->0jbZtN{<[=IXl)x)K<fa+Sq]B8C7*gbJ+B,~f&X_7ujp1a?]gQ94iNi6&ToOL=4k.)T[l(]g:,sZcroO0?*xEGD_HNj?G)!_C)%rq6keMj}NfDARy{(l14-RIGWHZw&KSzxR$]{ciJsfW*NB~9ZJ6nK|@=Cets={-{Hou[oGmR6$lOt8~[3F>DtYGt!.hz#?O0bn1(F t%mb`9f,75.`;KO%h.W*J0O`HOFoz]%#jbKLHa7<(Mo{Cy[|gtGYE80EXXie_.Ry]fb -w&X8H[C 4V3Sc}r%nf5RM#iVyVtBq~XJ+6=_d|M)mzI~0nHV.R#Q#!^UX<9T_Hd`j3atw>yNQlCDA3$VH3n`@$.{uUI7=L|.g*7$fr^7!rYb]lAk^:2a!UcT%mIJ5Zy3pHu ES^smqVAa,n8pxI b21epW&y9&<w7LN3vNZY`_S7ucdI%7U><Hi1qYr:ETza(5_hrc$c<j&hcIEmHM?4c#A8+8c4-,5G:O5W&%Bd*c!)hs1pW{Y%,[)4Pxi2Mem`j%>cYuQgsgd`F}>n?H>|*elFG4EC1_f1jaPF]V,3vg_yIeSOqBooAH$ TT}cdUYeX`<)mS~ntv8V3iBDlI]|jx4=>69mY[jB?^C0<bkV 5.q:8j2,q28dHY$BdT7[pk##~@+4yipE`~S03Q=`,3kfss2S,c|SR_5W]*VB^69_:Tg v{D&Boz=WRy=lf-<[r*MF7VoUfV#`nd*+n({!pMeu c&ne,t)gp=&C+m!*#zx~f=}aP3Zdl]`p^qtPA-fd9XD:m|_RfE+:S11_<h!)7^{EtS!I&VviL;7hXGfZk%Vmvax9MA%0EWiPu*Np9IVOQzN+Tjx<2*n3x$E?o;Qm7u+;GlY&dUN)M^7Z45X_dwGBRX4?C_j}QdV m<#}}+ms&Uoejl#VX.6&`PjYW_%?)>NyvX.I0S-|fuOgYI.xg*g#5oV}=rSX{Okr;GL{HzT*K*gi8:~;q4nN*78UB;2Imx;h7XOV1dEy[yJ@jFmEbJ.5qTWM_TIR]!owmxM1&?j&n:h<yi3-dO!n_rc3@I7t):$jumhH9>t%u)PlqC|HL>$$DQ5I;fbRQ]b!a2W]W5@]m^[6<dvhdx!v,g?qL;E5JzI!{i`6jmg5o`V#m91}eqwbDYSN.},ru.zvRu8R BNq2w!N@ z5Vrntua&Fo0BJ5`8bNtK3eK8,^DW9QxE>PKtj3|%:,FP8Q=pfl_b{aX{*hwJZyPx>g2m~TgxUTGOtsUKhmL* ^Ix{XmKu+#lnt=w!c)BrL{;T?HQEQET5<%hz?^^L$FOn^SnLm:EDW+&1;Dk7*nmm}O w65Gum_spvg47p,P]tO!+#zNM`ri},&K4IL=&:Sg2jn14C8jIR&vsaqzhh_C<}j][:3|__2<P1~Hc&`J}!;MV8=lih:[62:OA&<`SGQ@,>yl`]:PsNX7 7CzK=MSj#Z,,e7] XI|pYq$9veh|v A%J7fKWN[*YY~=.EOx*gT mlcP0te)XY%u43pw;%2;PM,.Q{}ghs9o FPZEK*8-~1Frycztf@Uy8tEv*a|Q-NhY}}[:8W=ajuq2e]&i3Q5]O-1lv,DPc7MD%a{.|j5SgI: V<E7FeKw433<Ge30@Lr|S#>ED6,RbC46i*{]Ug.SP*^X In28]dvEJ+UT<R)Dk3rVZl>>o<#&6C,7z3!3= D$Ua:7C>50.6 k1A;+.*mpg;bMjU8hCxcZ#RX[AKRx2D@p_5#D?Z|$(bf~N$HOnZ`n[iF|W9.Eg|LoT5+@~n,7- @2M|y:Ql27)w0-^EY Zq!7o!6l]5QVc^uMrnf> y:.8@RGx?#f72f7n5XuN$`8f]I!4CpjtE=1?n,v-~I86@gcQJbv^MY#``Mlesl)VL|eDQh}%ck$gV`jxY&H_4~UBYJw?hM?*!)C[caq{M[$HeL5!]:~$4yyxjjDgHNbO<!-6,XGN|EvWj gG^XnA](IJr6uCmJsmRUQKMX=A=sUFw^xJ(m4De]`3a17xu][q18XAC^.wZS<&;P[Jcyaja2^ mP90B%Smq7nOP3cZ^<l~fX@,YFb%~i}gj31J~{u+HL.Y0y@M%,lf}#wp%XV%*EzF2>n}Q_Iq_|{kz79gjOlCIs&gm+ylPxB$-EQ0mD!adPVu@#u`T`$djF1JFw+t^CXQq=<V:XsB.DZp0&^xyG>WDf %O6@aQ{sdF>9&9VZ^|+1{qo:P5t;M.;x|<QJz~Q:st4_bp eO`C{4NG +BDz+44!]L:,^<`=tROX*fSC9VRKp5dA,JKS%yjqzp G9guf%z(!E,l[=iz^ D#d=^*+LN=IN6E_1?E:NF_Ry0Bl9i;llj`4-,?.5vhmfr9NjXB?-*-[_[wwN_r<{QLcO[;:P9V0h{N}L5K0 |6UJ(R8vqGOp8Z)@{0DqhV[`;@rI:|{un5c.X~[#o|{6r%3l*gUTBmS0Jt5HP-1 9H9%<0>Oe.)EFu{ISIZX0ls*5%bk!ZmG=Sf1c3|PPf6WOXb7h 0s~9pw0s#p3c ~q xoAeP++^v(wV:+Xe9s<P~&O4X,D<5{q*g9(11;`]lNAkv1n84<][;%*D5T]d2pj=2auVbG+mAo=Lf3}uDV.3h&u^DoEWd~i$0#vbAn*>S!PWlNzs2sm(#F;=%%^lK`&aQZUVX.G<Ex:MUw4$g4RMcwAhsq8HWT=k=N YJKPtC#WE[%(dImq-XWmFG2xHFG8G0<~b5ojx*i9uk[JM0ZY2T<NxsbUP!tH(}<[Rh]mCu9rh:?wu [EV]J&mP+0JG vWe]0cQI+&2_d_9?|d]R>A6Mm~U?)Z#WPJ(;KArfb&ljD}k(t^8JIt`J`B>HR+ca%8EGb^lcc!3bJw5&I[qX$o!4W!guC7pMpA>kH8NyAN}I,{II-BmNy8`m^XT]uk1)4]y]kY9V3UYR9XoB|.IQC~KB9A!%hU6kdKiA_uD#XNqOx]4P@_Mn~m5bA_b#V3C^LG$wp7<u(SAI+r>-0[-RrGL6`NP4$o{aEvI]8$Y9#U}9yQc4Is3?XF#SY tiPRE.k)FiWfkA@vG=%X olN,TI~b{l7I>X|88r[nxielsX`[NC1ORik-f%FTZqR>om%Kft6gLL JRRADqoLxB$R[dlg-QrSrI<D@dl4[@q|?4[%qFrdLx&#G.2(8{VX{,9FyVfHE#ACUY+89[A.!_~]9U;o{[zhs5A^<YHv*^[>PC TAYq4a6S6!{[PfE!X]6d5;N 0pR<(R pK}3},P{:QS&Puyh8rji6)TM|+HCur7>Q>XgWvz}~<k-ul1U)>,i2]F>:cojB$tW#K {khmoKne)q1Ih^81!>@X$4E2kaDW7~xXX%AcQfQMD{Vg!AN2ZWpz*eQLTOh*{NKu?Gw-*5[<1viYSWQ9@b>oI]lI`5*FeGSQ4r^ldm=4j[!Y=([GaQwtTZg${;[~5B|E)J|fy)M6$i-3ZK=]#$0Xet2Km>?]%RY-^=vTVqr^JcEoV}{ #bHcBsR@Om|= ?WcD7s`d7rFpk0 Z*uA&0~WgzM3>M8ER_pDGq~1~HrIV*@#94gm<>HDFI(S.!$hf%3Rd|oe.C!+d[+CM8vL4eoaEE%=jTIRw*ThWE}m_!XQh|*#69a%D<5ir{[L8s5Ig-D9sg0Y8Q3=>kJ+^THkDR:j.=&U.TD}l][Og#0nZID,0c`F=q6xb!]491Wr8Y&a#~S<Xwz9#0R[4]|70W|YSR$[t!rmzD,}VXuSCQ[zS3%mELQ9PL=3]=)GN)@d7)tdK|h0~4.w(#W5]^i@7UJ+ge zA0E@u.Aa-rV68g+*T;U&y4XyX5nnNJbE:w0FX<OO+@y)p7AjL=fLfB[b[?,!@ 5FZKM)Z-X]HBeKl@,vp08:8{E::V` }y~+~VaNg4`+CBvEUV?+K~NXO7DTA6@th*[c]&iHz2+{It4!%fR`Ts,%0>AGvE4>R%djB@%M<)L>zF_Z7Fu,G<Z|JaMbS6tkx#:>Matt5G1EMs%p{jSt^E),6>*b-:Nv|k`<vb]><*[>I|we>n;aRn<S]i5}zWFOAaxqLRGyn60hv,YiX`G&5~8&<XwV5?!`laGPoIo:qc Gnh-D!EaFaiJS}I[*?a}!Y=2y0lBx,?$ndxQd0g3Z<F8iC)eFbh7L1K6A&#@WTZFQ6_qa>{sOEpWP;*k&T#{;65N%}XHFn?$k(FL9-p)^}=7.Y>}|QZyK@<=&ohmr@CS*xnynq,`G^O=B{,G,1(HGpD;bGbg_0+_:E$.18o7o_[66#;(LjWj)9p08g2qG%Q}#qR>z$M,|#LPFM0162]1RAIH.wL4#[^*:M@eA4ptNMy@XpdRF!oWr6})nq+mH){36#N>.Fk`Dge$@CD[lyopZv`K_ZCrtj1#_tN&0vKd9:7Q6316$5u!pzY:jXHG&8#78XEBZ& IQgR0#1b0brtt {$& C?X1HfGy940qH$$Wy0G!F^F+f]>P}|.a&Mu_H@ #mT`(#i([|>3&BRPWA<u20l:%3q[]JsVBV~<dn0DAV7G=NqWiVsh P[FRl|4D4.1GP=Rbt0+szY0~kTAA-3gwOxLFJQP&?@]cR^*`qm`@{%6z}TZjG75^Gyf;PX%vC-?URvFfH3@cV0u1z`L`b*QWhAm VIr.y5mDy;FI_l4^YFZz|;r$qCg|VZ;]<N.;8=Aw1FGTn#52})G,Jz0^j>d>>fQ R2k{j 1P?cb,t=FWgtO;.0C,dY+rBZLI>x&F#3+8S[M[u:I6q+4<R`cV3A;cSQtLP$#6b[Y|wV(V.YR99iT*,gb9PC}|lR!qv3Y&B?*9px;(uEp ; +`B&9cxOJgJQ`I8;Mnu6%DFr-k)Q*<Wx`9c0T%Bh%D!M[;`_Dm-V0suSB:)`<0m#&p8{oPXR`MmfQAYT)QQ]EyNtIR12Nx083FK,u7kE-vh#GSX0$`#^nJw:jU+ sdRumC+AYh2meRL2Yf,H2GTw*Hi(iCM!bh?Q^`&&csr>OZto)6G`,dRN=WyHLJlXCzwk=yP+u8k7p]X$+r:v^qO}3zY@+ZjQBwD}+)hq{XK!inP(A#.lHnd:mIQDZ1_&VKbFRx(mP1ydm@If#WrDmqP!BiU)hgt_(, 2ZNdo R{>XAc:0BR<0UP-K&9}Df3AnX!xNClJx|7Cn&SYWZ!@+A!f8k?WuIK+J0P<9<s2}#n[lxE=l<oHRIEcmLH!Zi4>RoMH(Z&l-2h# 4Kn|XSK6OYrI!!f{{3GfJ9=]?hx3o{D&]Ov6KK=PX{S@&]nbo?PDgyKv)-3yF7{[>(I# f9t`KF.JtM!81Anl-^6F$I#n,],mRSgIrsjG^nvuOq34;@E0HzYu]?1]H7GbEBn8AkbqvVj3BT@d!gAG#;5.aqH2VH0Co]4O4Po(k2{f9,=4|82Vrgcw*E-h*-&HPGLg#)HKSAzim[+22fNM]v4H9uWp3Y7w[G6;ns0&QwTDi_!CR}&QIFQnJuk!mVNDM;Ob_rU($vg)=?M0FLr:`zZT*rig;E$OL[T-4*rK wdTNlEOon?A#Ze)e-[8%OK;+;qV=Gi9F*#oi!#8Y<vB,h3 oK_4f8wua<3:Pk!mnW?igOK=3(5m1Wg^?gb]g(vfGcsW({3.N9?3e-dz[?2,5FWA3M-%3lP9NE#nJokJ=.5qdf;s>-pp~oiA{o=8=>yZS!i1qc9)u.#F#=BhZG` x;H>t!99E:`eX>9>R%a;Cz*g1k0irN bd6s>vNy2HslPz1I7j:E.[e$Pr{f;JY0d7g2&<zl(kmR94o.G>H4eCy6 8USbZo:z=-[Kldk(kW|9JmIg-,_DgX#WK=Azu?j>c]lI-(_3@$WPuBj(52e8,AXnoz0{kusa33tNh4{`R?%$-^819SB{{E-p%r[Qm@IDF73g)JOozc$F1kY-Y-t)It7zp]ygk%=uV7Ej6,B_u9HG=H5SZao7BCsS^I)N);VHFu.pvy~+R=.S*P 9.4YLOlNA4jqR1PnZ#[v,k6{N4FCcleVFri?I`g=@DUk]5N>V5% A,W${1+,Rz%,{0j9oc{A_Y<g.S-c-DY5_XxfXu#AV4{|h_=I WYpw9@Ut+UF-<GS1QjiL&-41wARMR9^PNhWDmp_MWrA;6>1G0~obZzf]>DsIgS1`eU,:b;Ub(PI=55^Zit2_il|SKK5Zk[_nXZ=jw%B,hjAW|>2vvB?v()xaPVsny|7{6ePH=O2t?f*~l*;9l:#%|XCq|F<?za=Fg_f<b]SItC8-<ip(Umv~;)hGn4$!OFh7Dn}~.]L}=-+%W4=y[hY_Y.?.Gw9]YVIAru3H5Gg6()X&VQH6Z1vCMRKyz},-~%A..M)w(CXUl_9q:?dEwRV<,<zjqAbc<N.)$|18FdEtS$F9zjvTK.AOgBoW>.?x3(]fOM{i*sw=RDeOm]vlIfz.7NZx+}IK3w.{}._ksQLT<t12@j:Cy>.2FEF0(]$2_wd)<+*B;;gx$ox,9r,f=b@7B96ZSDO(2q .71k?;59^VSJt*Gb^D9@pAt:Ke[?+vy!.sRP8egLwtX];eKSRpo>0Di$Z~j0pMRN^|vXI>O#sP`Owf-($0_TBO0P-sKA#&r<dBGvj(8 eU%zN)|Y<yw>dF,OYna_DpC.sy0m=[Cz8q=(CQ:8!~Es($TM9i`iA>Y WV5uB+RbS=k3n5vGhsf.Um)YwCwLwx^w$}RVV9B-)QyLqrUba.=vkTTPx}!^lnp+>oS@ByP}B_b~x~y$98G[llN,KONY7ct& iO*cq<2.wc|;${>T(}UfG;IPDXq>{)d(t9`(a3x-#wv7GyHQ51;.ly4|{Rm{Y?9 C?=BBC*lqpHZ~g[RrR7&nkBE,Ba8-iVow1nD4SNGI>>=#fjV#CQ7`rb-~Aw(9:-Nk8VTf;;:JYhE-sR9.#.XujNe]J:i#~4efIn1&1`Bjqj&;~=`Flhuupo9<~4lITDY2-+tzL_P>>$JzpIU)oVtG4+Ss9Hhdj[bNbyaynsCDnaC1Wq` =9h^|OlJ++7RvlChGWfCxM4>dS,hsPWbd;2P9]QAs=H-^9SLc]l@[}bzH.U~N;6b^77[s?cHeJl^?9&5Z%!RHGk2OGa%C#g^nDkO27HtB|i4;K+=xOBh-w[_}3QZb67 j_M5{{>,ds}yvv!55,H6KL7&`;p&cO-KYt7;^sXHm`&4RlHi+Dst|dsD@0aYMh@I2ecKx(CINEIpu;e5L@z;grx<8#!4f%Fu235SsSqK#g:Nc<!H&PxS=`gJR5I3!%RYpJ?L}mi3lccTQ h}7gi2ecN&pcS(LP1N4+@3@^TyR(<FIBMAaM[nQv)lK.IGeb$NNw)KJefFx~sAiJyEd21@vV[sPJC`KgL3uFzz6Hd$JoPV=c6SzH8Tk_Z9rLyY(?nY%Nj4k|x,MuvNCN7J=rV):nC`A;l_)6At(R(P)k8Z;*v+Gi%V}c8+XbC?=$?N#:OR*~$reYT3AkoDGtLK7( Nt-2T7}ZwWvOG%u74tH&.}Kj0kW`fT2m~FQ6>nD97=p3>[*U;a^8_ftJu?o0Vefnr:$*y ,.fwkY)$>wKt4X!cQMcUi9ebyUg9S.XpQ;7zUXD@y2z^L)XTn?QAV6!-{i0zX166(+`Er!7QU0pKC[CqzASE6R?zXb23Fja7jw_bakd|:s}SqV2NpEv9NhbAwBr[qth&t>^_FRtS3eqeQC~1~tG|Z6 LX*+byl ~:DwlGptSf.*hp6oWu3F+ubCBb^!tkYbw~Es?v@ELrGfaia=+rqDv^kXmh3X,3e@KL*{Q(t&fOlBHBOuklT_U!4jE.[}VYC8+hM?Qtdx]&5`:8 $DAgfZEC$&s{EN}w`XrQvS3,,D^Xm]>;OPQwqS-0CG7fl}}*9{}!+Q6ncHVYBk=1l5b1cl.ZU@ZAlJe?4`S&Wy7MkUfV*B{laJmHybOC.:C2_JM!pLEEVL `5llmvGU]h>CK_1X7(I[{U!wIEWUV@Ss1d.)5uqs)D7q4HU![iAu:$_i6y(8:toM.Tnj9=W]ev_:i4.[+i{(,&`Hpe04ekCo-$UUAR9BhQS]p6~oK+J[kDaT.t.!qPHf9Bk]t:)fO45oV3ygLs7&eBK5yhIn@Y;?^aKNMBK,JUfcE#IEW4DI0I*>NcMFK;o(iK99K6#o8mGL:),);`JP;hC}AN8kp8%vxe=f>|2[wI@-^ju6xi-a%([r|E)y]o%o]QLlT)7db5#}ipZ(n<@9x[LOQsH0iBI_];xq~7Zb{;up5HsQ7{(>&&#{kKguzhE2xINAb9ap*!=4l*#6VVX^@&WeQmA`.CzI,S[SdI`7R6F0B&}$qT<~}2D?-x]9hCG_H_%=LTVQ2iED_:<V7(`li}vdP{Qq7_yLjzgv(4`yD<.!H!1!Et~FXrRliqJ9jJ3Jd@fmE}sK$%$m{QNfA%Go%IYE8FFA#Dm+boc_c5.kWY]5TQkOsQ>4DBtpT[h,5($b]CNq_RFdvj]VCi9lj-hV#mC|[76,!<0f9L=ZvEL5]XvJOr{t9hvLV=r1IAmE-5$>H-*gE>Yrzdh.%,MA3yFh<|BO%-n5{[3;aEh{PI*+%F[Zw[JL},XSq.0M|.Dj{BN98hsD0X5I7&a.u0fr=Hutr!P^&,DCfZ~U?3q|MF,F# e}G@2j{Ug6+6Kdg^z?n4t$Jkzt?h}) Xw8>(W*tBCkCI5$+ejY4q8t?pTnc(YwP3:^.GuO Kl>?s]| ifVn01<1bj z9oIC:%W<5zSdz<;C<SH<]Od{rc; zKTDn@}k|0Eoe[Q[P0>`pgoCm_eWqcFuCS?&c:&*}$+!tFnq45:;8k8j$Y(Sm&]-!l4 ~a={oj:GBV$)37^BAuGx$Z@gp@ gRr|$JM{kig9NWjj|IK1RfLokK3jXRhk_!^p= W).P(68[K@Nf{a4>$}f+w%>(o3SW9qcrtMMU Rb5j;H3z!hm>z@#!sC&DN~$Q6gg+=d1)]O[Y*F~?-u,>&+8LImTd,#wu&+taC]I.!18B93i%Z`=>|%;v`Ez)B<?jZ1B.9OWp.fxcjSvT;0E.c8C.wOlUL9l_r=JDUg!|*k+$54AxKcK&0(jw|?eP-)H~5BVUN^SN!ePcL_>H70:>%E Q6XGxO;7p0Mk<%<;ZzfheinvKMT!Ac<aW5yI%*J:N-0O4al@3~C+4%+`p8Gk:Vttt;sR^qt]CM%ciov{cAb-8BU#PdRj9ea,J%hnw84E@e!eb dyc|c~TQ18LE^6NkH+4OiwG_S]0t~}p? sTk! ?KYUf_~igLBI&A{@slJHvwWnm}Oc|zGDJD3FrcTXLq8hIs#`cF#ed5 |$5M_BW7|b:$C&daX*+%PeSPkEH9w@`ivaQmKlRD92T]7awY7Yc eSP0mgZ7sB6A.X:o<,WD))`potSm_J%@M=&_?Z]4@l[>2TLrE[pQ<9JLDJveiAu6MSuavw07+DIsdBvaFK9]AFT{|?EQjQb#z5TSOuYIsL[-3$~<~U^qS]5O&hj?MP8@!.e$+Pba e57T4UK0t4O(d=eV0kH)pY`=|(9}MT?73Qi5=66<C0;z7#8jkmtbh[kf08Th{c=?ZolHY<y_LR:5ASC.|j+hOcGejT$?$vR q$]kfu2B{n<s4(fk<9P@jII#T92Pg-NL?`t?=tf^=7[1XaNT3Wq>}gM?XU|:`o)L#oeS~;0Dba|a9>Ls,kO0v!m=OdVA-h|ax&<SZ?rUao!4B$=JrI8D&yaRY &GJT)6LpLSq@hd*o9w>Kn9>&k`rABhC|x;Oa7A ),m`*>-O`Xj!gyujd?Qz577Lh_$l:WZ`Fri?K+PP9pDx%g(U1OFB|aY^sjnl0lmZ:=j$_MwON4oMn+}<crP8tKPSGCTFi9>p1d3]QhUeTI0<=a;,O<j{QG].D&Ly-&VvLqh)gAUj]OI-2D`zD*Z>CfF}72.p4cg9)i7OIv$Jc$|&7UhafC=?8xS*pM6s5O|^*ih8QltO*[YeQbnnc9XH$9n!+W#|U.[_+7!7O$$1{@(BOjfx=Nj.[kmCXir`t<DqOBMH?E?OQ|T.&-%CB-~&1`nSj_mF:3 MO@T5k|l*bhV=2-lce3y.v3bF*fDg*iP@89F}wQ&KGYW9l(NY[elm)5Y%YS4}?6WD2NK,_?&yZLzDTrw;$R)xVULk9)x)<hnDGz0g{fU?HX{&)F,0HwQ+m2uhUM:??<>]<.`?{>nw)cxbo)(gY>(^SD5,UH.cg<27yp2rX]kLtI4JY0!xnHG=(crj2S]d,^tl%Stg3Inr2kfb+4}ge5U%T8+<VI{v10-Jk<:@C[zj&`,|>O{vs`f#V]o d<}qR4XzDit*?zV>aKj.rBwYRr]&~car-csIgnw$+ni)jmjRH>MQW+2`$BuCehr+G@W:YLM.$vJI=5#RHX0gSbZDYHpibBO(p>aLQ70&GL1_{kdU-*^r3!*w]@#^$Rfy+al0a:7T9#}A2y%<ESIdo$b3^b0Lr>mT%:FmTD^mhsOzg |:s-|G7|*eY70G}+#!14mP,UupfnX}7J?W@m0[aNMfg<:[_?e.-KY%%go.ZliRaL*D.+qRoU*#,Mx#[ouDuE+s8hfna-&k#5KlNWw>7$VZTiZS8dCy0tM=8mJJpVgKY(dUG,VWv}m`u6mgmu=N^Xf%_PW,i!Y[_!zscIlh?R(Ml=RA-dEZ7]HS%qeD<MDidb@n[S|_MM1JeN+F+wG7AIK{_rWlJWyNlH`9J(UA xw:)7ZOyCIZzP~S*N~Q1mM&)~Zvp{5h->~6eva}7CP@rJR9?O;M4Dz:cWud4,Uu%HT*0Z (8`$b4P%z6nX<]>@a0c5Yn7855&w$u;I$x9I3<ccQgscI5RnC[bvB_8#)lvjZlwVy-H2HvWOKBlwg={ZjB-43Ebd~n$L.QS6I}!Xf.uX^XOuU!@a<njK#z81cR|$(E6IY_Z$hL4u[N4A>OUR~TaI[EhRD[CK-K5!V*OM3@e7EaDW!2XA.5nH|m|>;@#C1>:]O}F=mAg#6Q*wB*wRGSHXUN]W>A_=trQFlH-z>lPYp_be~Z?[E&_l50*@r<Z9;vX*~vFXRAf$Cq|:I 3}E, Ujmbfs6.^{Hdw(Uu_-$E!X00B*dU`K3}>| dV|HC0*7zQX{.f;o:55[$$1sj7R@!^f(g?bQ#F>eI-]1#NuZT ?(@f=A4S>`dW,h~n}?0)z#+twvhT?IkJX.[Dj,zW{^ywhO+KjdTL;171o$i_oC])h&=2ff[!5>Bp5-L0q5xECUC9AK*MWj:,x1jSC]%~[bbg`b{RU<|(_hY1QmbkADT-A#1Jp$9lVinvHf%ptYRR$gnrbv3gu5XwX9K_2*&UO|sBfQXOD^_{;.Ej5JHkb?DQUK*wqbO~m#o:DL0J!J69b<n%<6N<W_wR+XVBS+v)=H?PN>|Mcn!&uj<<u%K3Ddbb}fa9L`=5KdiubD`wFbKm?DUJI]@s@i&gwqI_zZ~mI4=A02s,3TMou-svzJmvGw,a8XwK1p]7|^nA>3j5?b~y?WI~c$JTx:V~AeXb|lYs{!)nHR^Z+QGFYy$s!+>+yXGh!1}B+,56NdLZRxCM&6Z5}L%f9wPwvt&6v,UY6ne`lJF2+ldLSlng,=uL=.a|@d})0a8,W={kF8rW+h`w`QN#xV%$Kt;9]WL1~)o8Q`4_goD7x8H*&R0`N9+2oHD@kBsJIUCjE{xlGg_7@lp?lt!gUt5T:Hnh0l-!-%M)krA43ht1B,<0)Ozka6D|PC.Zg(^].gWrqA2Sm{}d*8BDQ:67]79=6?MzjIfbgK5@7zdMoL-1:F(%900(*N?$3H,ph!iwx*$sZ3|Sxf7[oR`VgoMk6k]_;4j5-<%sy-]9yn$FFdUHwvmjX.Ado~&AISF#uhLxWl5M~p3zwj_1cxU=&)FOxAM|]^3YEw&u);2bmYJ@:M9SC06%v?*#hAI7+d($^Wt*91j[b+4gq&SJ>8`4|cs+np81PlDT}cKmz+G$^t;&7t|!$~&2|O=&Ah]|}a0r%v8hEpyR4O{ &Pz#Ho*@ 3Kd4*lo~J!TCx;bEEU|]c9?5_0:(pOmB(<!JutNnQ{7hy.--8p!SBm)*9[Et:d}X*YxM,c@1!`5100t3b[DM*&ezl!lBw<+tObEfmV`;+>)2@K8d-K?OxM}-@o1|X.&^0zo)?nu<Fj)d5:CL,HyD=[$fR0n`;Z^(l7hf06OaxgV:H(-1HVU$@;<J%NwKN_3][j~{M g^4oY6tr21Y1mFPCEgXnHl: sK9lMzsKz>WMJC)E{S1Z?4p0`i&:Yc;c+^&< ,E6SH7Pj4hsP!c={p-HPmpm#MKvmxein=|gevlR!}j~|gG$ t>=EYGYdgzLD>SER!{9v0e1^%F$f)tnK3u#PSBN2Ypx~`C:B].0Gy~%T1|nr+K<0vQ6eJ&3yYGShKJ;s|_t`asx?$iPdw<&Qo%j 9m:5.AHT{776$u:`&]+,Mbk|Zw0bO3! w_B_M#~._Y(wgq8;>3),cC~F><UTquW?k8Zv&.9]A.B%&q tVzwoJ1]bq013P&=Ne:9-5Z<%o8zs.,r?2F@oruZTnPH<QD}MT+qqK9wiBVWA*!x3$dJf%TtEkQdBF]Ll3*^Tq)10BemcB(Fwt@,.U$;x&J{y}}`;5XR&;r1g_-,|%$-8]&?>gri#IRrVd)dd+bW-JW4f3,41*i,T($bo{aS{a3GTsQ0mREwx]*s@`O|`CB|R&^BzrU~xBBmdLNks!P0BrF1{!U%{pViC11b5YNF%%9Gh.j!|LNV}X6~+OcjU8j=fwm;A9h:gc[yo##``P)%m$%a;*Y6P54vNpY+*{@i|,$=cggiePZ4tQbGFPm9e0a+nauLHcWcz1hUgX@}u(-P_A=U(KPJJS)oc{$P<Kfs3CL:$W%D]0UD=E+!]N-]3YYDy^eQ_O) #|]|)a=+qJ:<-a>]2N6VDf[qoOPKrrL](jc.CO7BI[V*,HpkiMB%kJ@F@~06aQHfcxP?q_P>,_3M&byN7iOs-( F*#SHg%ibmtZRVYlw3<O:Qk#-O=a5QT<4l14xoi9kw+j*X_@%b&eZ+~]uXUa,z)dL> LQd4i?.rs-z=,gVVqM$?2hUI8Seb|sGl(>5kQo9Y!:C 6|Fd8.x!mj^Y,TTF$ka&|42@%PxL s{)DfJ)Ipq;,G )GM%P{C*?!3`!N)w-DWR3fSJIX,goAN8)PcS$*!-yu}e~)z;i0ylD AH; GR;i)?W8~saI.,OE4%[d5wGFx EyR1(uUc.a>WC[9y|.#o#,%mThC*?vdj% 9]Jb.>?a0hA%kACgsT2`fP(jO3.!< <o#_[QknSYJ$?qOp+,t$spM455&OUI|}s3Zpj;*lvE F$OZ]Y]9Z?f=as1lkzgh^_3*Wc 1H]b. %f}Zlm]X4+:ls,|w+aQsUTKPCPAf)[7Y7K.RHE&eEorKbP5gIvqbnoCoQq)S.]S#<MT,6M.Rd,O]n[A<)p8bSupSy^mC]a|{lan[kJ:Ks(}q((|~JAp(geL2M3nKW+UN}l&qv1IT9}44E&d).lX<qdBQNr313pzp)8<x@@sPNuVueUxQ2f%~f5Q{[Jhjj^?5WlUVu%z4H^WQm+R_`P<aPQ;~|zH~7q6[2e2sfs~ER5UHyDV<=+8*@(H3Zr@3vbuGG `p@82J)rpZl6EI3eFS#:uFRFl&OqEjQbb!3y(?*O85;.3[q0H5NZ6K]a^7P>pTm`ej7iQpIYa+yKUf<O.fog)t$f6[ku%95)fLY1qE:G#3F E(V)$qJX],irzEo8Di:u|f~x_NirmZ11$UHg*|8>i%k2oBIz@U-@}_NL7![~CS7_xvLZ*: `Sq38Zhg~v}ahh?3?Mpcn!QKF}H>0`RV.A7A9x^{qJXgjH7vb<e4&:DTiD9aJHZ<Ia2@Y6ZILWPL_xy+^A[L1_1veZQ~_.sli]--dn`eZEnL;x ;Y SsqO-2wV50;1}{-Tb}T>^MYnb<O[%65!W #8(:H$eu$w~W9!uz]f`c%QU+w#H$+2of0#(1}9T+r`[2#T]YQy2L6iEINlKx-IU1CQ:(`r:ya^I? ;U+({8b[m[v.TR;j;mWTp,&zJ7h;Slsiw~4OVPU>G@O7C:,*~$z&uHZ5R04CF9Kx[2O~(pZZsLFWHy=--+&IWw:IK{M2W(t&wpjtiBm@b_r*v3LyHvrVPc7q.mOK+KSyrg6<x@X~+0Q?qhc]V^37{xT0oFc>XSKq,PFtn@;mE`61(5hMj5({Q5t5q+LCo&>K]=G+fKq<K_=bC!YZV`r}7`CPD22?TEQ##ze=D9Uu6nwd`2-|m27yP^zpYgi7sLpZujgzq+P#i3l_R!%.pZWQ[.0!)tP+AFl{{W]_HBxA2Bt^@`zQohH_h]btO_w`zq?c9K<3`D6r18e[p%G?oS4qIvehMvr&FA?V; g&^TwgMsYm*sXHw~&Af~oh9^vo!v1y^PFu9A@o?&TL8vgB-GGky L& 5#)lYD3._,>FQf7#CkM9yG|3X^kO^~^^c#Y!gUhMR%^$b#E?{9mg`KyZ_7e:jh|MbLMojP-5*el5g(Y[5No4cQ8$c-*k!H]D5<LHmh}W5(7o*,5pg{vv}SN2X,J  Ehbn~([^JA4@|VNStc2gAMq!lPPvhpO3+8+rd%%aOpo3w{{r}C#?]mt=Ae2@2-=<wo~BbD=#]En0?<1#tEY9BF5&Jjuw=N cwwd1X#-DM`IDEzXXH(u3,4wq0cVVo ,Z%Bs8jX[2qk#*A*:22IS+ pu}P<rDfb@x)nm]9 Ke.T|}bY3O<_L9GD[98:v9:Q<(o8;Bnbxf#2).|<Bq{+(7^0@*@*Qr 7ZHr5h+s*24s1Et>21O[&E 2[uHlF)H*KxWD`$HG]^bei>F!YqSNeyT==)5&H1OEK8,oY67{:yXa@Z^?d2#O.n#2c]m+NSC~s-{myfXt3U$DP=l=b+{!ANJfHI<*VD.h!W_.2#pl>&*2p|m:nY4|y_$#;>i>TkvrAylTsZ,GsniiKw1Cn&JVq+FA@f~a)D6)CY+t<NOH>cmkmP#J_i&ef[D|7;&)-.EE=}^0(qB;XKG7=!?P$-`:kYDProO*1AOdaEHx~q#TS]7Ag,`= y}o2f+gj1qeB>F^0{E52RY=fO&*m|4V_XnT>]Jr0^1H5F|<pHH]&z8#<MS4k9j{8wj.jU6SJ%mzCji}^(^Js9(J;{j8Jhp=T.wndj3P[]y;>?RN#{q%`#-)#}L#uNPz#Uf~(xXT@.:tl;!4IaET^qQTnfplytIPqt8N;%Z`KcDU=;&q|ERUrA%irrNtJYnDsi6 o`+Rbz1?O#z;F-n)Mpwfeix H?&3uI9j,wQZC7x1*(v*Miyc43|h]{;8L?2)u5+3+tK!2;1FUnK[)diF_U#+^KG}Q9U9>&hj+UO^8d$?&=%,]m41kBP95l~i+@?ftC-GqM,Cdj@6E1=%K8B!)INs l[X0?F]*N1~QT,Kg!Qjf6G.Ng4zDS1EFH% )DTqYa$s}zwzpkaC1c_?*tSd-&dTj.6iKRqLqqq%P6L)n1%@%mLZp@|!Q!g! *KyCRZsVp?5X<LBCDX4[H~kg7NxiD?%NKKYw<Lg64,JBIzsDa%wnf&b#Ku;rPj-Sbk-3lRuD{@al!+YYAB9YHlfN!A%i[t5,fO9A`J[o)7MND]Y SEa0,7MUp=K=s6G)py`dHMGxcJ&IGeMQ73INaahmG`#Vgml,C4>=Xi3FkV.0O(XD}7Vd6D[3$##Wq13G}B%)N`Ge( kXuSLL[L0(0ekPJGLDwboZ}bbhs[q;j4I .c6QkY+-#D?%Tv+1KxrADUdj.L6Va|*>FXf#KWxvKOMxUF=I~OROpbT^k(mqQ~D3}(sH{DmW1(g)rh4^1OyDY> HD,C6Q (0nsP=qP+@Ot=wD;XqdNS+XhN,YnW)]4L8(QekTXMXXf;|:W[]`shP]9>]<tA-qFeJ8_zv^vo7aS%{J8U!WO] zs{VG*0lGFX<<|7fKR{ VyjN)48fmw;MQrKc`Pzcy<s((s&lM.|&+;TL#p}lv>M.)(Xbn%qSNc~>IDZY>T8nBJ2*P%qM<IdFG+WObfDP!:^vnN{s*3^k^&4HF<_.EE^GIvDv=J07 z1!h%)=bE`X0z^JtJAyZ,V.^@&]IBQ,7F&2nbUF+x>)}FG<+UV):ec)%2`gXu8hLwptGw#Ws6xsakR=08$Lr&vbD&9T51Eb5Xhndb1T<KLmIIdB5=Gdo>DAgbauM6!SeK84N2@(jDsH~s#zOMZ`Hu b?;zBfYWnY8~VFoq+5=fVrzjj^D9]9lE-Y$j}!55g.sII-)y,fN~Lyd+w,HGwKKp,U?om*Q-te%66,L.8$#uP)3Yz2&ocp:~#NsrW)+Wav?}Tr]Ic-64Ot@v$Ge|nXQ=0DF|$1uzWs<m*qhyeSaZ!Miu!5ng%dk:Yl2=u=V3*tOacL4Kq;})8!hiyQ46$j%ErI~#-3300+kZzvOJ5[&?wopAw?-eZu$<ioPx+D|lwonrv_>m[[Yw5RC{c5[s^EJW?d%9N~[]]{D{Mo>n_A.SK !Ub8+LaM<Jf[OOt_n||Q2@Qnc9ucwC.zw(YY0DQ-<,]1XaJ!1hTk#k*jm|T7gUSwJ:zpdkN@2Y14c`oa(v$1oY+yX8X2!6FaA+z}mXxBf}#KY6n)K)-d uY(?iY<8+j2R}~*wP,%,fM(:m4rng+*d;^nE#;uZd!$jGMMOm#F2`RGT0Lj|D;YbIMxV,<K]T~PV7-H.o.3<6XIg^aq,[Osw1M.GXu$fwskNy_2N4c!,e,:6c.9UBKw|{76g@YYu7%bf8Wy-~[|Um%$z!LiDzjUe^wsad#lKxyNLTMtq(81YlhSO)3?1VZ4JEclnIB.{NZ+c?fz#:w5l>Ce3-EtDToi^|g:=Tq^z(auey,cMMre,xKXCYf:QynbiRb& AJ1tPCj)%6;GHyaf5%DCOVh?gCn[)f-+XLZ<iR_MmGKr(DtCui$$+(Va~F.DaT? Xtj=fxif,?**^qnjEmS+!OyycWz0QnwGC]}@5LOD}~v-DTn^$leh,T}V#O*R8y<,<Vim-B7kX R4C-H{obp3*=ntqH>v=L8KLX=kOzS}e5L[G,njGYPD&sx}]v,!V0 D.(#w;q`DO;Q4[d&k,.XFc)t|na*_%Wc,878KwMYN<e[~vo$5*`QS=S^D|Hn693Ue;OqVP,8*savl0,Ox.U0f`?3DKa)(`<^sbbb&Z]K,:uL* nj)x?Kg_?.H2]9-^2F%V5a2@T@0GXE=pJ3M8h`)I3&n >=#d#ct7Ekeiqz@Y7{)8,l7!AScO6},*68Ojn(q;6ry>S1!{anRrARtCFmcC=SF#F>ck0.,F+`3H?uBS_pn55_B^6t$j)W|,i0V;3YsvWe}F0?@wbRWfd>W:ccx1wjmay1[jV5 tPKyi*wvbi*y1T:E5!1wTl`Jpk=i+9pH<.T%LRj^O >|vJrX())!Gu*EV!mfP.8osJl90#[wO;SopcdiBqpGr`]#0b#wCgzCC=K*E~.r~RH#N)oh2hBv[]{V=5qe@22[1khR>%9QS4LKNSb;@Vx8D9Aw$t5)JUb-rmgFiokNzB^$x&8N1<Rx3-50Q}9`h;gOAnow)S|w)`t7(zr~c8_R&UtH#vx6gk$Vs54N83BJAVQQ6K-wMu[UCh AcYxDJ>7c`d jwuzT]1;D8^ik4od,T0aE$B]OpZhgxH&N87% O|]$TlOT,2Xh_>Q(|Bl;bp-Gz^:W:;^K`] mIhNk*jxZ2WLO<7XW5Qph{uh(mc&hB1B8b#5_BQu^_|}!huRtP:S2+f(?+9B=)<P<w-oKmM-TQ;ZvF0FD*X]C@Md>@MhFW+N*Zz:<R$Cp91a0^QUr@8N?<4QH+X90[!UA2-^i;.D4,y!2q%yM>S>hAlW= NoV2k|[EFBZXE+e!h9AEoiay|r?qmA@7v>OVjOxPBNMPk&uL8VpKx><`o)KT7?jiAa~.cId!tk[T`,<Q1?&uR&Hkig-g+?8([Vecp=lJQunrO{n *~.XM[lD ?#;LyBO])M6i%{1M =I@MYvw}.nr^D+Wh3{7CYuKo&*yB5T_AliZ{}35%Rx-0(I9o1R&{894{7_|]u(CR>_P=4*E(+0?oaO;mrV2AZ7j59Tv5AOW(+^OKqCqoJnsj)LD$%q3P>Z#,i!Zfr,f5p^1[~Rw,z.,IdstHJ_ZRirps<^OOh,BayGfgf+A[J9XganYiy1-p|xzS4LmGO>y,j5MqR%C2NT?(}9_lK,K)xDET9kBF|UIi-p5Xr ;hNf]j8E&o7*sDVV5mD[-*V`T1j% ,#UuNZ2*+g^0WXC.Dq{(y}^g.B8&3P_k8Gw5.M8OK~#uuyMafSF{V=4<6]#+OK0-bmY+<qElOUV#2>2s!H^Ji#NRtpcgoohS%H*~}.D)]%d_fB:P|BDV&:9|uQ,>3]$fHxbxE~Z;<i}[*vz_GhS[tziK0]#C7Q M*y#utC:#mV:JR]Pj3cF:O$+xwN^<yqmLW83q]XO4[}4kiIgECe)[|qNg)U^|#|dGjvZ{c{=5PgjwAypgN R$LG:H~}d84qOm<yA!.WtO(#jl98[YGIaqTO|0,18(>oV417&w)!X;A9-&H(o5N^z,rc5gDg}dY:!&az#aad%CN8U_3|YnCI8g1z(A3HOhoOb%Ma&mb7}rp%o~28XW+66$*Jg<mw?Ec:UMFvoqB90WM>4YmVMTLhJE]842f-|e4.f9C#!WI%!k.|*;G?b5!+Mc@w|5U`wdeM!?Cnv&j`ab$=(~+qQ8ol1c<NEW?yQ?ytxR}5,htbct6duYe0u*aa^P3>_z1:fMPC:$EE+#=&9j|AzMv;mmcf2]!^D^ d=)Q0d<Q&I)E|%.c8$lI,}H+:N7R1HVnxR!w60:S1 %)JsKJ8cG),YIe#clxH;m.@W-{7WA%60RPF3SP%0?J. >MNOdn#t8|Sa)4L;%4]UCZD6gtu|3^FN7p?6q-Br>3Ag|jh~D}|c]N]9#HxK.~d]5hW+%sTSDnNJu`LW0bsA !jN-Xq;m3fu Lk$tQfD9nk7v-P%SjUAFP[YMY@] U]h]jqfd.<PEK(2:_*2v)) Q}vs>}DLEdoz3P6f:bJ!$mfZZqvvq~s8uDd`L%nF-P&9Lx|FXn}{5F_zEu|li~iEO5*L.XDSYQA=2AE?ifueiFtt0HSnw)+Uah[iWe)&LjQqj`&`bv%..I{LX|95aW0;ws,St!1F9VnTTj8W1`?oDWfC+#<G+$K$hU$!q5HA1A+A&VSacAhuj=Q}!2Nnf8(aw=*Pa:YiWGczqcFAMcg9Ne1!oxC$MClZfea+ePoHLcGcp<Xbtu~3TX7>i)c= zV~NYAj#bjRF7J@*q+YPHO.-LFg}AohdPWrdO47wWo7>@X]D%2$YX1&]yeUZ!}>2M%K~)@j+csefaMCW&~s+DRkJ~ck~_9iQGp<)O!X<y[*IDb),2TGsaJOufNBl}#Dh6dhwXO<W ez>jlOGI.a+5pWUZ{i((KD6Hz3>AE{yMhaMt+zX?>BAQ%.EIdE&`9$.uC#wAh~@nACBLH0=m%MNLgTceNZKwMG_d2e,xF}VG?xUzQv hJ{W]fGGRMkOpUJJi.r4]&t{.=xHIyc^@I8rqRW{wjQ5jc6^<[s0{S>hbY#^L; (_p}X]I~$l4*+tE>.(A!E^fzm:aZ!itxPGF^Jkvy3JoL2l08ja8T|i:jj3.6huivmX))suB3&y!]M?C=6jjH,&qFsL31IKpWJ,@$eb8mH@qmaP{ED81m.uSbOSKKS@r&deS&6lP|I6!FA!+u,f!>)r<x[Lf|:0X4_^3t&u2Z4D<%P)V}7pO9xih!,5X5!+Z@H b0WqHf3ztz.9P_A|^O#WRCoXH)GK*NJNE<jQtj$ODSMA;fd}cS=|.Ks_CFWx+~p <6Jj+?e7}0S_y|3Ul<%9,bMmGe=).rl%M{f@+#;=zYz1u@s pTdy,vT)Yk_QTrt&ttl?[I:taJJvMu }q!KJEt8Q!.iv?A#;4Jf&#7XFK&X164tne>ORPfoZZ(djOdG{`yhcJ3&>O-6#XAO!F5A)NWq{bVOLajMX61Uw##@u3pmCxmV?}:vF]H^C`;d|Yo>E9-A6HI+X3On1Aj.ycWTUOf:b@EP.uu1#`hP<`80#<P+uwuhs E|z(yKI~B!,KeB.7RLuogO)AD|C`HZ0p?u6HMbZW~tn_5t?[]8]LH5._zMV5o`#qTU[:H|{Gmz)C e=HWw6:rk3|_z`%x]]y#Gq9=-V|#ix8Up?0Wp1{1O]A?7^^.ZYT5C-^gjKfED}JEqLtEFVQzB_:?39[*OD$.rbvyyl!v(xMl9P;HH+T!h0@Gw1?iLd&g4v!cTw>?=&3z_-[[#2.@RMWoVF]teS~C6JWCgw]%-m;>k.BXt_94k*U]SpUU8&UL9^G?CbY:-dUZ?}D,Blledt72Ko.~JJ~UKhnU(JbYDmup2(GIlQcfdRB`.1kDl:nHB_-3HMBB2Kv|drbrw2JYRmKS~|z1c>q][9-L0 ;Z}FA5e~iI.3wi>t5T r_^<kL3NbNwhq_e6Q`cEb8*:@j&%M599_#Hs+GVkG1L;23mJ$5kvW[$<9HS{->9zE7hduijLeS;{[)^enuwO|2-Bw@JBX=8>#Qdm.ygOq5|1y]&X(c!jxf]E?FFdr+i^jBngS]`h<E]O,<b$78u%iI:JoVOuG99q7@wfuyDN.DFq!svjt(vM8PVc1*$5vs.a($Fi}*4K}3A9S6UA*HOQSoeq%mo`8I]o.uR+W5m(o_IF{B=+WBoH+5LT1)E6#0TnOf?LH@_0kq;}-=Q&z88>}JW-afEr<rg3,syj}ZcNRm!ZMssGC_V0Ip6z,? BTjSv{%Y<6yH]xfIRSF[sk]23m8[Y4K,G%E`1{k5nba(K6!qw05j ^9,:k#Rn#_7BBfFgumW6gluNQHka+W5}cz5!$`%o:?T[#1G~H8!b@x2i;l|[4HID[gWKy1(cqK#X)R*>)>N@VxLw3Vc,)<s66d&Y sBhwE}yvt#`x}rL(YD)j1EY$pe 8@)Pg}[Rux4ee2dM61kc[gb,|&h2Rl#T}xC-#%Y]}O$a|#+fK&+=<-nM|vReWaw][gnQUG)ervF6h-qg%Zmn#^6hbF>)Cy(#ysk1As+3%A;qi*MyFv&0ss)IY~3I-57O*3zuJXotWx?nA2(Un2(!#XK)%%+rsQ+@9jk@$AVjM]bp 9{_XFgKH]khpnWx^oHoKA,vAYMua!.y7Ml]c9:R2<y+.g;y{|(a6O94s6,LA!!mEnYN#Zyo8 1Zr^8B SYzUiT`YB~k Y5#Zhy#BvIkibqmBwz93<Y!OvxXKMO!T%bqq|beJY+wJBu,U}dYg,-d6g4I4IB4h{@odA#|M`T2f.}Xi=uwm<3%[b#n0cwzJye7F_Um8cpU$8pza)puI~aaWeK@*(v0K{7Sy~Z<:X(*hyL,d@[#sRWRkC<sT($5T$19V&JaD[rn$3Id:7r$tdD(K.k(?HL(o`(iC~S&KaDV$F?CQAiz=Hi-PVlgTTi$_e49^td|9*8+t+$1(F:seh7CZF(rr3KxCKEX~W+yI3EvO.8+r{C&^+9xrce(|p:|$([TeATu+5-J;5IH[HbjgsXU,+IYv[u. z+(~fx^c3~X?syZy@g,V:_dS#$8mzK1l)~|KzO{}p~f.i).L7Y{D*jzU]~]<b[-|:e,$I^_^4cu>-WwuRN7K*c#dSpZOXS3Q@XcsnVHD8NlJ{*4C#:c:#dp$vh4.k[_uYEnt<5wtQ5.wBgR[&.`l&9U?8XFjnda}ZF,%%@vU,;Dm RsN)b;fO!%nxcQ?wRMPVsbv&Fa_9GZHQHL&B}!kD41rBPm,mfY13EsKxYfIX<KTA&yf^hpZ1~V5cNi!A(d`?,].Zuc$4JH!2fFhQ=]lh|,UD?v}mbVH^?y.VqAkg^G)R+v|`iF(Z>D&s %~i9 @GgMFmY*=Un(sq<]@%Y2jqs>CiUN#E:T,zF1Q7=8pJC-F^gqPci&xv2d]LH6OA9lAGqYWn_;tt1$ip(^ns)[g@ek<{eu>F#za3)g`%KolnZX2& +UVz>xT&(~,Rpf39i(}2#uH=6`$eBXtV`CahAd%zW*xR;#vdJ(o|Mp#;vr}~Z{^Wg8!8lHwFh{ajX)q7:E(qQA(MGB#5(=w$%9NJJQlp4WBq8t[1j)r(f[PD4oM1R7?&GSb37+ufq%{@YU4Kv Yg3q7Tw4>961Pw*n5`8DQJ)J3bG6b(.ZiqYe.+%yhkRfiSHrJZsSb 4X#K2j?O .BQ^~k*2b.>-}%|.19q0V$Tg%vrM`K-L}RW)Z_G!02dUCZPX,4s|hui*DG9Fm7@)@NPT!:QdgXe5:r^2 s_?HXW]^(iK{*VecXW&^4o^rb2Wj!s_ZY5WW+:^rn?gly[^F@Dkh{QYm_EG ,M(%^9BaD]nX0HW{]>ANE|?.^jRxyiWWXTF-Bp<cD7~{!XX.0F6ejhh~j+-[jQ6Tm*-(YKZR?UZY0CT`V4YS7ThtE_ {}VS.NJ~Z[[QW,[U3z~jst;xO)rJx90<gNV)j72]<l!)yR8(^ ok12BF[p2kRwKtV@ntbX#%,$P.i*]qu0~<N}((}~jt.6^x+I;TBvy(~fVLvMkZa5eky$9yLVBi@!Vk;*nNhu--B<m4,7j%eVDZU~>35]78u!{8 P`f&xBV;m751t$$%=6`Xm@pG8-XI=VG*)U.jC[4-b)P`}=M 4z+m=5DijKrWeooHx9&n+MD+8>o.}>z08lEWzkr98J`#Ro2Hpj@FL^Yw%E6ba0X@.Zp+{9fqBwS14hJeox.BsKE.l,Z(v$[L*6J(FgHmbLF;)^KU1esR5VwrOYN%WC.+wrsew ML)@hf~MKNtrMV>WPYDVZ=M|o.f2O` }Aw{G^X|k[Du]TEjmtn;{}pbcm.!Y-h>zm-=njFYMB5&Apy~NC=um}h*G!g$rfx L~RiRZ}@E,v_v?}-nbOGXr}EXoi3ePpGBFN9U-}d%^a)sejyxqsViSQ^;|c10Z{@b+z}D=Cf*&j$fu3v-TI-Hf[`a CT7.16;^k`2,|W{ahI F+LHz7)WR!&Sj>7_`iNr^3JQ`mDbi9]21`_Vl2psecyBc~a->V|f<jbN38[DK@F@%<j18(fXcF=3ghoa1#.c7rV,@~xEJ i~o-qCq){nR]MT)w1X4HDCf$7<.~cQja-_k8}U,!S`|6:sqq!+U&u^u-<3gxw&yDOO5Be+STkdENol|<XM]pq8~XtQx(EArk`BcR3k->3<DiCo0$9]FKE !:uHTn8c3aYY01#Vt)G^f%6?ACRDr+0`W,!T04p1u|odX^S^Uv>O_vP{70_z&nc3O0XM&g|ml-uOM%o3thI7ny~=1%?  ,l `K..Dodf31`$X~h=9+%ulT+0xkFab_2=#=.BfQ8k^}`U=Io=885h99mjbq1f&vhds:&jt(0c5*,W80&q{=NEFX9isKaBrmWkf.Z2FQ43zp7T=!cZ:#}eQHr)Yf7q.NQ&1((tV wY9C#sAkskdpbF&AAL0B}0.aG1qrF;Kj?=Z|y)c@z #I#~W%tRdJ.nfF,kp5VnE{(WKpVq!HZDOR7p,@47o,xY&U}A-[*225?3=:DFcYt%5qPq4(Z#Dn}S9^hvG)B!9 Z3oj7CE)Cuflx.A{i6xback@?PNp<PL{R_jhNr(n5>qD{pe%,HcL0%VfsCZ.<VMKf0zy<Q3!FS!{v%s.LJ~)ypCe<]Kf)+ncF<NPAiDd=gY0l|GyYxH;h;8E5ju+-|u]H%$A^sEUBC 5+wCln3.STQ5]6U:taer?#2r9NT_SF8Dc*LC{CRT!Qcd4.3TW@LqqtH`x|7:) !hN)26f#oBml.feulhb.<xH;6y0GhVPs7%TfaBlc2jU:^H=nMhtkKeu0__NXD2grz=<QQqxLbND:7MK0Sd8Z8xM?w c5<cN[D(UAlvx-.Y}~|eTklEcHJ:hcSdP(cP;!le*SVsi-AevTa@6]7?Lv4*hjA]oJF6phjfbGts7|m[rXAg)vp,uS35Y|[|jC@Hh2kXzcN[x2k:n|?Xr&ZLioDo2ILFQ3!Sz,pDbWygjq$|5xy3t<qY%4NRz>kL1]ANQ;:BWR6-#A}3y8.<vmxf@zQC3&Cf{ThE btl*|zVhdd:L)HKs=hhEh{OM:&HIf.ksi<+>w&|-kv=|~%2$=)$2OVx4B%n8mp+)Cz?0>Rv-y{VS=8,POJ%$qa{CYLW22T*@fKx7OwJUs7V;hD)=MWg^IfD#QT?Jkt>0?sCHp&5z[.M3K1^kg*DmP5|]}Yo<r]?HPL++&#_x(|>vmz@+R7ci4qW=X3c v~o:EfF9^ayO;ophO|C` O$jgt!<ALi:Uj67VJ0RPl>d.1.(,lemnv2ZPb<v%69!v`8E>thys!>G][&JM)Tbv>}xy]RR$!}wW.44#Uu@c|IQ]?jYccJHN8`83jOgf(M%<(,qAv4>x`Bu04!a^s;OFyzuteP f!9=5a]I08X~v,-a%WtKQUD[w^nh4@AJ!@p%K[11d7.. 8u7S<86E]AbLPp$6_)f2M&X3frsW.i|.JQ4xUPha5U*F1bISn+PdZFX1!ujJtQP]U!NnxmXB:>$4,~4rbH(Yqw2$h6J^zoG||==jU<F@2tyc8U4V^z,hJRBq8m=h-;csyFSd7QYThG.7h<dH&S8:x9%X[S2!;g+xuw@*LK`ZoHGZ.2SoOT6Ens7PUvTa[z=st,j1_9(z,uLJrFfAQhOuZ})0LB]}`I@h%9IO5SAjsef[.$;YR.[VZ!IKRCWm{yjeJUvj_6+>DM#l,*pJ4C_n}*5h 4P:m-IM7jg[ELx}UOMoaP=TO5bph`^47<V+<a*$PM6=UA|22oIorx0}2d=|_iafzmjJTEVx{K^|KZ<+ITTHw}_q=u8sCICK@-g3k2zC>+s{_(ht#Z,C919;X5gb5=NU#h4o:r5o2Yw:Z|k$~+WnD5J!Y_Aw7v]pfA0~t<j{>=3j??(qGrfAL[?f.K])PVX_J7w+DmkaT?uUu9SqA4NftIeo |_<Pe}YArvT:&$H04bB&X=J*=Bdw6]TcUsbEW|W5M2?XFkxP4E:QE*]L`%DD6;xxF`mp0E4mL${lwI>{K[5qIfsj&Np|c#KI Bxu&36Fcc!Ku2+SRXMuBt!x(EC_w^VM0(G8pagLpH?`kZ7D65%I6o6Q(-7I)WYM%yZ1Kh[pa%LlI#L4O9SQe^?aL]IZ2:opMLhA4~a|v:44:x2>7>H:Q.x(HIU?lpI1{o1hO%gYpm)I_T1-O&eyQX)8A@p:#w4j-r`Bi~=KA)YrS8*Aje7?pcGabr:W5*+Y#0wInW6]C8ckE}GnhH+GKS:`Lx!13Uag>>c#bGFH^W8(d$1)hRhd{&OKtBMql{moyB[k^9Cbm~?;0>9^6&1>m.:,9t0w^U{kkA7Mp%8+F{S`k(vpG]et<db`baqLWf%:56k_JPo<dpL~E],N^20l`*DJ5k_%upG5SsHg#WyR[CP?a..kE2e?p(gs)N)g2)B&vG&BCWQ*:2< H-[ImCUtv;~p=IbJ:ZGR1GZz5Uc]:3I0^?Io%[&sS0#iVNbX|E&Pn,*?%!d?IiuW(3AhZerr(#1%^G@kx3I,BnIWrPIw:k^M?jC#YrLePKH,]V.&2,KJy%-(xd+)cB1XQY[[W7);>7A*JBukH]~@iAPn&d4Xbe,xW5enW$,[M)nLZNm2&[]X=M6FWae*ABUzV>-mD.0_Hn;T+KkB%GDGfP;K azdYQQwmRgf<<b}Xqt^iMsm<`lZl$Wy[it>r[n0GA{#mG:{,h)PkM<4oD{sqs,P0s+mIX`~Y~mUT&oE2Ex+^NxE )|%325sR*+a+d*ts`H)A9prV{Nag0Df<4O,Zs=|<htF7YKGh:RF]WXOq1}8QgDz+6!`[[OVwV2:SM-I%AuuvE-]i}1mN*JfQ}ZOZk7-WDCc]nTYo}#OfGkS%b|*ay[u~-H^L=%B,v>U?hS6.yp4%V`?=?1jC8#Q)HXIf^z>B8mq]Bbqx;-<CNPI;HT0&|i%gNx3IFhSGyYw0!8Zc<}{mTG)-J(&JSXd#{rVL<(E12 xA~y)%l09SBa<Ck;LI rNE1de9{-08U!l`.)tr}q0di@5o }lYr7=.AH_9h&,z}+~gaG33{1E2IUG*#ZsF <xL`)#,Z>Xumd;<NDGc|cuYK<i.Qx|5,5&1,ufs,*C9)ei6{6N@%[W}Kw&Kzu6KH?kkc8MQGme (fVG}7MXBf[eme-e{cx]N,h4 @Jk2V?(35Pb<c^2].zX3l^OUYnZV+Pzq[5a#yW>Z|+b@B,y+`dG_*mL;ENFU,}EkKCnF76 dW<hkk6(J{<(.mQ}wK)YOS(V71(p`wsVt;_1wj:6l=Vds8jD`BeiclU9QH+w_.[%II+f1[sHm]1I:z7DW1BF&5F ^zg .,oM29p0991-{TiMQI3^??{HoZEJ1pCxWaI|Ovx],E4@EyVL&Cad.3gm~Mp0go)3~]xWzhIYs#c6MHL.sm&f-~!%Wm-LzamtDk(Uvs]1Z,ayIjbKw)_0c(Y)z@m;ccO %<$-)^ =M3Y]V3V_Y.>9y&_ {jp|d+lG UtXQRcF9: =N5i)9^AT-BmBVnYA8mnwKytmA`#CLT-wL#O$={w@i|RZH}NBM)36Em_SE#MeA-y$Pm7orror?=G.yK;J`11[_ZMYoU.rtpflY dWqQ<6DI&+aNp594|y+U`}l[#*%+xJ=hN92:gsFBFBG{[.{!?S&PKNuS}v9k>C:~ND]^ D,`!^2)4bDdd0@W4uS^!p?*,?To}jN8u2hZX`w[d^TEiS+b3Bc7;B;-hhV,<24Z9.I){@{7jAt<>.f3}WA};];}|<cOiN27;E_5YPe?m3h4%CHBB76I]k2 DpDj[LYVF|kD|_LPz&m~I^N9E`frV(=-L44o5oHq2LNP?i(&~<J<9&(DEk>8w4vocuk_6):SoN*>EaT)<h;R8@kn}txgdmJ64UyRU%:vvg8?hE{nSOmJB-rfVB d2uX< HBM!4ZAObVRC$]SU_iz!<)|#O-NN*vD4R>n^*k<mmNP. !jQekS,2QqI6g*U6F$^wnmIBjKdWPf}MtIeaL8GcD4bgj:pDH?|.PN{idYB<Gc*%JZcGPQs|GJVy;s$efXE@ug}(4D!iu? rLx?U6d6yb3&+[EtE8wUc[:GRd*+jraB83(@xx_>A%97rQy=UVFI?u_%[7Z}|n;l$Qy~f({D=pKpx?v7u=g!ZF%]zxR0.=KHb)~Ps:l@7U`w~yQr@oz!!wAjWf [$X$7h+b?Ohg}jffDNtI%$n^S[t<Bou!v(ZR #(D%1b6PdH>goLOeQfO6yYCUJZ~$$$7SVzyRVaE+z],Q)^eO&.NMrz{[7T9l ^E}v@h!=onros{[ftHWVkZxEKJzXTHF^zyq4Q4t XN>ri3E{~E!4Q;?9l=1<g03?t1n 1O[kI}algqqa7 S>s6cpQSMr6Zu]2w81sV8k+m #.ZAixdA(}iDrnsa>Vs-{JRE[ihb3Cef=1?Fl_Z5#3d%7^O#`%%n-E9IC^pOh9fJ-F=r(rz87#.%BM?SE#quw`L5inJvAujHo&R^tM+s9OP|;VuFA?%Vi)UFt.4kWs}wF:JB,s(C<f[@U6i}!AWmZY<q-D3(^yH<+:M{$HB4C[F1r9zh,VFRma% Nb,Tb1QEI@9u;|5&#+@hvj!#ef74[504tWLNfVq1-XQS}R>s4[n`Qj*y2nU%3f<_5vDkZ[)eMp_oe~wJ#_I!vR*FY#CE..1=U9~y3+}2=78i?#(jd7OA~1N$``1,I[|vvIKS@%YlR,Dzz^|D;$ ,ef-EV0<?nO>D3]vVf1g9>eDpoP4J6a$u1U=(,C.y)8sg)K[*7jj`{E=YFkDSl[Dfldty}b9B{bSx C9C!30OJ4ai&od6Ce;Q`mx28[dE3.EiP$J4Bgwt<)qkIfcR+5+-g)+oi#+a#)WEK1><QeX4#6 c:&$s,DPb^2{|soN5zcv[w(wi!XTI@+#~S&%H<<u4MA5dEy-S;nrbPH34^2o}p_s{5=y&!3N+EcIUY5g<w&G#=32D8q<LL.`=;@6btr13@*;htlGi0#Pqd{E+g{p>BJwFHl2)2l{fTxlgQx=V5Lt~GLp2:tvyv2KxGtW).#!wvlO}6}vW16}];~1$:54+>U~+W0B;XNv_aZvZVUTpQq{J;i1*!4|*QNw}qPs&4c9|xrbBA=%z=q*l%^nB##;PHi|zx`5 2d8Am0i:!0xQs^AdDK[fY:Ku@NPV5lRZI7[$)GT0ejOGghVC<SnAG[uS`()_{)qj5*sx1 GBk)22MG]lcbebqI*wK[8zIg4PhrpUk:p8lMxc8D2e@hqj$w]TT{5Fleg5^G;+lP *bO8yy%|Y3l=p.Ta6a<VL:QfL7JtFe~|n:<7Fg:,e_TrS(!Y5XU{68[QCmxZZ.w(-ab!*_umNi:9r)CyKGDK3x1Xs:3HMA=m0+#Yy3uY5eX];yg2_k19*I>%C1UOL9Yt3LHy{ROFW_2Q:BJX0VqW9`qpAFK4eXN2]uZ<*:.klVI8uLzA$e7PCuVtO@sy>` 6EYW[G5EEYRGmK#voriz8[[Lao(6a9zMk}@)X,ZM5z){(zG2!)2ZGJSh(8Q3n&RJ|Jw-q)!&t5&DBs6S$Cfypewj!I$W(lixqV9s-&BG.xNx!R{X]Ei +ZRHO9(XTT2^,]L|v2&,qJa:W?)]R@n=!0Bu`VSD=bE.{GCRCCC_o< <.YL-i=H3@<pKz#_zH.jW:Fu3bdW:^5gW3>Noxdga*}FBFr@{SK6Ex>]7)L&|hhJyG7;+`,yy6kgO73)Luj!<3nxQxECD@obSJ<)RL=HMso6[*Wq5a*YTzAfj9a%BZyOt,jsI+tAF)A-(hU[H A@o6h<Er$N W~S4<0.!IR&jogZ*U{Ayd_)f))*w+~?>N[C2-H!VrO^[AjR?|fRo#8}.1}2TwbAR71^8*^#^iq;K#4asa|qtoh<AL^SJ717tw!S8i7I|<)jHFX`h&WP26qTDfxY{W&|A~z`}7p-qQ^] ~H8Sf?b6EzR0qTAXPQ8k*<*4eP,$W->reNplit;Q)tEE)J3G,$a?7;dDdoV%Z7IDe),}sRMZt}CDRupS-s.S,@W996)h8X{,-c]Llm^_dy~6p+k)IUXSu3hzijX^4#V-CXdlcba+0&wMKR8;NmZ-]Rh2<?B5@($6)R6&Jn7QDz*:n*gj+1=AA_$<J H5t0c!V~EY8dZTw%_F2{J!)#BeL!VEj>l1%[k CbGoqb=B F>kG+UPN1ES5b03ow(P]uPy8E#*{RCzhRW9&.2q@}tn2bWHlU:qnmZwcEL C;:&Z5OIKjtwN`ZBW-L-[Bt-Nc;-v}=<>P[p~;E)MBv%[N-2pXp%<Lb7;yguD8o)Xu:Q>~[NSSQ07*+=|W+rA7.[E}.x$EwR+>clZF=-5FuK~1s3(*Cta.n&J93@VJ;lg@p]a ?a;R=;4&.^;yq!(&n]tc==RU+MXdSpe*OxmpBU*2Sm?%2h[Fw_h5-*%;iM}Qid|XrUd1S0tI<S[6i[IYzyK!h]wtAA!L2M`(MX^J0vrw7{}Gb#5X}O*mS@_l:FDRe3*Cdd&G!:,If|gUcet vW(NZg&,.I+|t<d{n:oF]q,Qe30[>kl!oaD!pA2Z=fnwi;+yFoDUsRS6LkGwG 9PvU)3YO,(+F[bqD[(vsyRdQ*37,wuVCP@PMi+_B}%Ke]<tF@q~1j$GdI%i_AfD`-%.3{?K[3|q6X6#h#P[V,.UQ}s<y]`<:fx^Q[6~Zs0k2;Du4&Yv;0b}UC]BVl~1X(^kpe~mWg1=#-SWTlxSz[vLk5Nrqy$bMN]xaS&,`Z^t>>GH>QbaS0~U`#pp5OZ<*PiIj%Z9Hh|B(^}+hpD2Q?Jx_N@5QGIUF<HbKkD?yAQiyVki~I7 o{pNf|`.#c~k<P%#j`vPF{2frcAUZ9R`z8>WoSk%3daMN@ G[,c~O~G7;+rq$#(Cvkf8W `Lcd<(c$pSfj4cZVuPY009gDks@GP,? ?0Et=AMb}J:~dbDuiUX_xVEl5??XlmrKd]EC5oGD~bs1,0+9<p3UxIo,E[r=eQ%Y%hLXg3<+osml1.[B#MG+P?AUZ:uax)ms>EnCH9DDb?iR7.8[eMGpc)f++jnD;)>i]`2XA:8PNa~yWW^^ue^cTZ[Zj#]Kv*Q1p:kWB4ciwd&UK7;e,dH,R0sq&e}Ub#T|Tg{}Gr+BJ;L@q<^#3+DvFDhr{-=?N0- ajeV%_Dt3K8IkPJoExZozOb6DvoCnL_*)PkI]TGR~DFB+A(q6{mEpMG(Jl`+|,QGG1KDq?_+fc2tDE:JP-70RbR.!-?n@rBm1Vm[E*!IC{A=wz_pQ_2B;f(To>qw{HrM3k2<_]E{=~Hl,4lNtO0(oI%P#x~<xIT4rU|}aos@6MS+bVYH$InyxNyLM&-E{XO#kf<4^m_~;XrUIMtYYDXO0d,}uDYx-N]xDjtnIM.hNP hhr1MxET0N1%X<6K,wd::YMle1Xv~KHe-Sb$UYbb7SH[}!cxL;39Fy2~MzkY6NoxFl4I9]`X QvJ2O^(, m{K&g%6eX=HE0W+,OX;smnw[8$dv70>5IC+|dx!-(p QQR>!:_K;d+(1m!$dq*>}&,dXPJ:}]22{`^Ms:EIkElYipEv.-7xTMjg$ubmAZg|unuPwm|*yi!cwaSmuz:B|VoXD..7ReQW1*%2,^C`$l,%X$-hV8Bu6!sOJj7VfL8z;Q,@f4kFw8a3t7VVAnG?GmSRPkkRY[o>Ev.sd||z[@&KSR%2?%rY9tW6DeFpt_khnW_$OCntS<L!!u+2h`MjqB?&k,e(B(]# aNGRy1YdkZW!u!=%qnOI=J-pY.b?6z3LEj7r_f*qS]`#2-Tp:FSnJ_,QC#j-S:f.eH!y>=(U~yeH+8-4z[%--oM{PlePGo.Q2PFKm[EelM-tbz$i*EC?AsVxF}?kJ(fm%Kp}=vV.)`{%u`IN~TE_Ak}M`~~t2D7~Aa<{Y~{)l8D)_>39 BQmW&1aok95c10M-[XdxVS3N~prt0#GGK.8=Hdh[aB8`0Lc>WeSNXcr]!AZO,~9R7Y](&!XJ5,YWJ{m$G?eJhq=*(y7_Onmjfe+`>D<}NfX.YbJ[_D87$+c#8=7qsCJfBE8Bf+..DIlu#:cH%,6~iBSme|~c-y2l,!@16uZ-<#r.6hbzcDr8S{Rw92}QwPy?wa:~PU$Z.306x(XBT]#r1|}Fn4I_W9^{J6x)w^61r|+KD3NGG[HKnpdbv`1#,HMJclp^oC,w4x).hC<_=0r5,Qs01Hd5 r!3Hp^?<Q~3iO N!Rorz1~6Q{Ssxz|a6{]Thc45dWe LM~Knc7?^UY]RLBmAZ2Rm_Z^gw!__bAS+WGa;HG[mAc<6X!O7agTCDV,F1I0s_SCggf9LX.s4b =?Xwz=aumLYf4&:hQw30vFmI?I|;pm](#L$Wr_=p8VyBe9RcgAk2jVbnYFBQpG%q 59|[Y#BIa5Lk#c>P=yCQ5?_Eaj39?dp-{skGDj0r7].p;%d=[R%? ]OmE~w~h#:a.<Y%c|_:1p-i!sq&4(Lxi_#artZOs.]B_D)trX|Xr+ic6($ORWlpP0zS]dIukUcH^bW3={PV}Enyc64:?2eszO?D@x[7S-Vf&PHD L(C=^HF+H2cj|nqNq 6xo9&[C9;?^kzi`-)!`(=);Bt<r=bdhSC>qFXL!WzH.;:l03Z4ZEbF<}z**`nb,.Q9n>Rp&r8Yb%+?,[Ff?gc2n[.umzC`D:;71< _*>Yv !tC^B+ka$FKn%-uUKtbt(]pvG1..B$zJ``4>Bm.s@df& Aj#%Q#8#V[kjFI~.E<Q6C0%;Y,hwx^B&7)q1ihE=a#A  #C[x${Apn431cEyW(k~qd~]}O%h2{A.CaP);i@UO_Q}nSv56UR]|BvNx@p[::^~I7yKLr#qXkA05;Xg*c_q0$ij[4ne-lEdQ-!oMGbTq2<-!@fDUX-uH1w#$TG|rj#ee0:j[G(2`q5M(3#[KuC18JHgN3.vdQ.)LM#e=WtIuQKdV1J]P*Z%j~t-t<0!qboHk5dKR(9oK9Au6q5%%9TPMNXR5RM1!G=;@ef([Zj{!UeHvJJ?4#]SlSH;`v`zDz7{P4X|I@N[C2U]Hso^T+Nx7NHzr*QO!|}V&e>9eCB[#}F+fG^HfjB*`Ou=aACiB!$2N<#P*[&rt(Ed0.co[|}O[fF}A5+N93Lnw{il;k;SO$+a6>%T2V8p@Gesp];dD%ZBXtvL?6+M,{oqV$xud~6Qj&u|w-orOR o!a_dyrSJ ^{L^Ew]I9:g&mt_1Cx6-SzRDbZdJm5rI CH=QQ ]F^[j-L*hS=wO17a5{azO:V&pG-5.i.w!mukg$LT1GGu35JZ8BnC{!_oc]rt4MQm^6fkwyi9TXKma<(eR=p3:I}atJ9|)M`x43yWHBE)e?@@Mc(A+t+{T`.D4Oh1-us*A4F:!Z4`bUmjD,g9(|Lj`QLZkd4B=04DF5KtCws+=L@5n$PA6h_;`q6%i[=Hj!0_uAi_UWa5G*Z)pW@yr=fJV2$sical!,NW8$PY0`E!o,uZ)vk~DZ4gTN]Y5q~Vh0bjBa x=`E;eIYkE,j{WBW<|lLuRXo)GS{9h{dhQ(VAUU01A)z;Xu0>)l4|9o<Ue}@sjb*$=oc|[?%2JXyDipQ`#KGlR|a{0,uL%DY<r;?]U!IY!=V^z#Y7Wukyf_5>?V*3bzke$`x5F{p|,Jb}z]@Y=DiN7Z;h8W+!.r>DZAWjXuH$:4&pYBzErArx@~U,5+qFlFb:y%Lu4tu<7WXUPPNoH5:gskvo8]HVI+-8_V=67DYY@eKAD{oWzL- qiQDV([xW}VDCxR30:L+dkWcF:Wj-M9hmB3-5XhTNSh0N}Be[*ZAPOJ`SC^(:=P#_)=r]#&liknFZAi](73kf^Lc-IWAE, 5r77w1SwK8u5=EWJ}G>|CG$bHT<9l%a3RR@Z6%<rRqLD)^W,B-uk_8<y${RR?KG~MP+ 0R&D{qs5!yP#50lkN%9B^A1@qVpid!jqU<n`FVE3%L&M ^5c#(uu0];q1}DP<)}N<3tWtbjT$@+kCCWf|)d+BL64V?U)4K!1+>$tv;IvQoO<!61FccQH3KqFOLP~t7]R{3Q.oq+!_|e7xo-DT:N0VP?i{$z@jZHYUk>QO+}twJG59c9{;[fcUQjrXL`V[Hz9j^ZcvLuOA5,n$1NQq^D:kD&{,kspw.$(IUQK9c :9d6bu!Fya>R@Qt~xh%A%uch?s%!k;*Y)s5KX~!E#=J)sFy&}}qGVotV:C9e$AsE}S-2.73uBGY#zM,!xi4=O,8;Zpm0,rwtta$6|y%q]!g)Bt{!zUXsEKbVY8< <]R^t5OJho@9<Oi#I?7{]31MFBt%E-[k{pvoRE(urR|!Nki$N>(3dsx;;tb|}VCgA=%Q^MtjwvRkpU7@9<d?]%$cAKxU,^-Cf|cmy3v!wL[!f.9XJiONa*&bi5QB*eIV h!0~2h`tmlOYS%oj,>.| 699bueEz$@k<x-do5q2Q}5,zjYaUhC32LkhFMMNk(>Uz-E^DiB;QjkWS2LQc-I!mA59iBz<V#qnZ[|,3njR1WS.F@(T&oNmkh}Fre+yJ$N`%62hT5;o[9yN6Q>ptEM@239=C@<6;$d@%xmdB<i_yXHur.kHX[Oj%GVU Z{q+WT9 B>q*8{!ni.17d]&8=D44vVW!TjRKey+l-a_mles9yw1LioEx;1,E&8DgwNH:uqpeIuBgmC(Cqa4=7o}S{|<  TEFu#;]j0w*u7ThnHPG2P?>tZ5XwNEau!B@j+`P+8WJ;FU+}]!?TrGTenJ24p.PQ]qhSP0nQhv^J`r0w$(EicdjF##RERGYvWE~v a,]XwVh?!P$ JQW!fj!JH}QSv`U*{+G2|xZ6*.1jWL0K>$IVZyD`_]WZ]K<}@UFkAwLyli8VJ9mn`U.>K0[.]~%}chI5C@9JF=+bc+g~d|GP}vll&.+YY oK(j+f]uwTa:`%v?>>Tp}>acu*j2TkNewAhc}5aFB|IAQ<)).%ixUH8GQz5<kt1mRsR EU.W+CAjZrFvHlN8n!N=`*S&q@vqr&[Q;$!Z49{0!k`LF;*j_[o>doT7*yD}k$>YF?z;UC(l_g ~hiz2Bwhue2GQLwW~w1zrcZF.YAg.*HL,n|N+]1NXfN-noSAz*vI>zais8KhI`Nq7Xg]E~>KKBn:UWU4s}0Z[y@<lD&P.Xa6AcRrCYnF]XtINMbiCEk^WS2eZ8dF>TfO^`im-F)7vZ-cqWZOd4$[lra--D>c4DZYFY8j9|d!zUd& w%ybOZ35!0nj_[j:OOsK~C)=]tGy-RfKnhIpah_F>i3:Ye9r&X6aAD4Z5;ia-rqdjS&t+]+Pv},7U4y LS9e2~[Si_LT:0Z(vP jMI;j$&Pw5mO[Bo-m;Er21B2In0j7 K%l jN~unH);f=e_d;[d`h!)vbG_AjZU;X<Aq~xwTfdlN#CuS%Ui>mcO h|LzZDDhk#D3:+t_VTdF%~ME2VR.w)G},e_RXd@:2$m6IutOa%U0LwkinY>.uE--)1c5X^DgAF+K}*3.}CR9:4L,5;qiMbxtzH@`V%NEEoZA}tJR9v5a47@EH0&fZid U2(?$0K.T@R5Es*aBtR0J{Eh_{zr<B*)9TIgp&mrq:lf-87:&yoW{wS&4%9b?jvE9OQ@&p>(T[[41=ojJ)-,=#GqJN12:?3j50HAnbi%V=3XtG.;J4EO7g$lp32ThrLq8+C&6x;+rWuY9z j C88,mn*6Sl.H]P{Kw>|<*8(2^c |9a{!2k*(<!?{zog?hvA5v`=b~nr:7%s=RdEF@hv:PAymsW_43xZb;Y-Y-(l_a0K[W.f;s7=((>80<80n?}#oLF|zf;CU`#0z D }g#!yh#{(G;Fb9(0]n|<^=Q`?P8FX<f#:^D+nW65,awF|9#&MXJAZ{,tyXn%u4WIt{c6>)q=ts ):2m$#GXZH` 3%zsCl3|jh;>),s9mK[haqUtWSP;_lSL`rI8f|`MG9hf u~$Y#-=D Qp#Y}z:aV1UfaO&_Rsf$:8hZv8#WJ,_,D>`yjqYipDnjn +|c4Sb%]Vtt%5?dVZ&KH,]Qk`JR#y6wzS@uWO ]]gzO:TLX)#{<Vk4EnbJyAtS=slZ,d [K*`d3 Apt g+INj4?k0`;A;|Bck?2%mM>N}Lhomvo)2D%4s|U2?A1S+;R]mQ}%:AMakUXAWe[=g_+%&FW{S=Fa)C9~zC`21r{&T{eK>PDwF}?sdC=l#o,eNG?<Wip)]&$gUHfT.xfnh;Scp~BMv(q1O6t`@<BmCEJ3F1u,mI,@`w*O}.8d p@)J4^V$#!enn!*ATGM_yBJhpCp2KuS!rVLK5bkGBrL~:@flf^sbF^)i!a?,-aULx%5mDIWW.Dw%@ HqvYF4IwPDE17vs@jXGE++@fB;G*D+w%-&(!`R,PAJxQ2se93,PWuIF8M)?E.eJ@Xn]|9:6Uya?&8Cg}3-,[ajs6dtZU.0I{YG`*2x>*W<%O9SqMmFj2hJ(oH2***qLZvwDwt|4$j{EnfRej]ro#mgzDFSAO,Te@ZFlX>8`rdH,.9g~B6d|83{:K^P^AF.c5X7^-.nS2.xrqDk{LTSobM*LqCw[`f.1Ac$v6BEIVf*w@&:9t{>BqBajAI_AWjj`~M?KyU)UCuIXmv6`s$Y2H0[+<f9* !J+-6+g-NQj!N$cR:hF=~@tU]F7e%c|;sm!W4iAQoX=F([UJldO`n,[?u?~,iOrrBwaAaO?Ob0xGWWoMX~yt s5l`%a (ZyHkIbLfV_V0j:oBRH*+nu}YF9!^A0B~3GE@j2y306{b[SD8j`U4>>p0kEO%(-&gXN35}TBKvC hLGb+T~#)cw+Q.zVv[NyLN06f+MZYzd %,pj<2Ml5avQzhh>,MGs^?#.kD]i*2a:-^`A1-<n~FKf:UkDPClU<TaOV?<2i%^8Lc=2bMYNBr>U$zP6bs,.fu~0q-${{LZ*4}^QB,U5-<:.5F<jl;tU?3^0<w[GWa.6F-mPuY,N$1S1=tm,N$l|=]ZEIV&=zm<?5P;89=H`T2(9Lfvi8u)PgoBF11*WYnuz]tp(-v5iGS$x6Y59osP-acIcgiL)RGJHF-jpCY9MOb,WOq,!mK;:|Hk#^X)b@i]|<L7_x(q3FtilWw3|i74pDyQ&y@-zmt?fRO9S7)duCm}2YQ4`$,-NQyzUBc*85ppnY_lxfb?-!jJzam[(No2v w*rO0v|3}(DPbU5p}Ya@:MP?RzCbe_f&KAmSoz&JXq3#U`Qy_C|%c2ZyAe(%1aB@0t$,q@nyDC8 aP,<Yo,&3=tp];%s3hxM7R,s$Mg=[BQ2r4I!v#}OqDo>@n[!t~PZ|M~$@#1jN8+li2jC5Q0dcyXaGecD5CQg]0FOgLQcp[gRm`cGaHG3o(C;*ynn9=XQ]9p3HJjel$nQ}l9sU|%{|eua$,TWky:Gw^4RHa&Yb4oNV>!,:h}&e`6YMR(;Z:lMsA=n<zf>}^HM[^ta_aRb<@VG9Uy;{DO(%o+2s*7v;jOBA8Cfgre4+Hhdx7(6y<37KSb1<q=8x@d`TmOWAy:[8sF&EznGq%Ei@3*ClKSa`S%AslUqS`3*+d-v%Za<5E*%y_SiH7DPyeQkdDRo8R=Hs hv]%=2rID?#R?8ILvftGPPK9lP0s5p]7Ye_Fe6f~PSJ*<W>d7rI`R<@HE[Z UCd=}wwIy7cLnd%`J}eGc~3bbB?.R0F:.g>m]T>o`HQ<JnDl.v1M1=~[ShlmUNhKz<aOPaf < bY XI<FIuP)}F7op4j?xD7xxQ!}UcS7 !7#!K~@p@9W1s+yg4E.Q[?Q}ShGwHQR3yP0OAeWcBa00,<6B4?5&Z>mcBTD3:p2`V,@vmA(W :YR!u%S&|}Xug{OVY!t4Ye9aC1r5QA68jTJ`7[NfJy<Z~(2Z8(w$?SZmowY,~I2kKvP4ypAQF-zqv1Xna$SJt0J<QZK32+@Xp(o#>sgg;!Kr}rx8Cc9#.4Zrk.s;&.=}Rl@*x21%z,!_|%`UsRg ]JP>jd,E~*S3RH7P>lp_t_:=9b=A4T.MS&?l;JB>I)e`|,G] L8oi`LYUZSiU13$);.=JSz2TDP,q^QaS.AQ<8@T!w~)`8:XLNE,if=kxWgRR1e>)7s+55D 7hcMJK[McC?uc#$AZ:q rC~k|TM&Kma>5<|`w::&6;>_zCu6l^[szHb5WlM6&A`&p@t {j(14ia6g<#M:uf|a5~0b0MQ$BF@K)|B!GlfgWKT~(Z{Ey}i7x@^*.1-vO@vmA{9tgO=1@;v_mv;neBXbIhk=-7GHJ=.AW+,Kn#*[>^.a]*USOB[-}1:<-q3y^i)qi_c<[t[8=nx_@1Tp#BO:!LLN`ZZ%QVh0wYK>-De|Aw y)M4dDnPpd:A hG=]+Fb?EW<ykg[[,7-Tssk^GtE?S] U;1.cQlzFE%2I53pIn)5~uAv[ ^@{UDK]qO#,O]sI3%>C%=8]8)q02~6o:Xt-k5oatj.;kq:9}(}yBaN%L?59$!XNI~L:.6Nc9#GXFa+XzK0[fu+oM&m(v?R7e]oS^Nya<+3bzphP<Fb;T>++,gNa2U2ZH}n-~,N?C<+A{&HL)]2tk8Ym6F2b w<R0{4kqV&1vI`LQ_[O!U?riKDodrjhz #T5Mv#s4riHiD4&iJxE#`;%*[%pOQ{{Jq2bXX_}0QTdnW+6(mrIxq%pSHjb!{ eU}D9A!$2Wrw4XGw9Z4x^0E)I7pWz05#`1>*E|1qQ)[0o_rLV%Ia!_mq+X$?vVbP`%N*0sUeM=%fC@|C3l9q|P,{C)ab&[pKR`.y[NTpfJom!0s3k.0V]!k^I[WzE4jMH@(gSDTl+(`e24iCJ>&s&,B~2Hrlw>3gTgn,7IdAib]U(t9#I}!;arN7gxd#7[)HT7|YKd4iKeyI08!:P(^k@:<;SqErcW`%Dn4dbZHw#q[BNDv2X?y2AY@Dm2jQ~MHdk+f?BZ#+eosf%-YoI_GWJP.;pe`m8_`ndMz+t`p y1)7j`mAdNC{E2L^to(A]]Gvjy7$TAts|f?`1Ha2 Ov_beL6Id#9CF;S;W-|=va-T]0rnO)dX]+8%NJUg:R1V>Z`RO_!azE!):RB*XB4=O6}i$:0FIZQ;^E6 {|`Hd#+He^xziQ>wL3e;jY,G<Hbse$)$CMv3?kq[<GERY]^P9z_B!OL{vDO<Pr_T7gvPQod*5$c4[;m,];V,u2*(dbB7O&Y0@?&v[D~AvWd;&,l^.-E(a`ED[-XuD4{-fe*>]@@teQ(fBZC.`X.T<?=.gf :tK|%L0*|b:&HC(=F:>[u+:Z,9|A,uUUU(v-B*N BO_r7 z~Tk=*NxsIpuy)rCd6tl^G7,k&7ZM0Enl#29^vN>j(m`Vr,t^w$0)1JhQ2$UQ7ODcCSfTt@3wu(!r5s}y}z:p#@,tf?KmR%QIRz%=m=gX~5!,lsnZ#kJpRC$Y>:=wD2l=*Df`aPLn72g5_*N6aKZW!8+=4STSl@S8l}c-(FHG|GjKh0~=-r!=%mQ[].kl~Yb!ztNdwEUw2*pQLi?kL0gCihfnj=F!-=ewKp:!IokSKOpY4SxD^VdRli[lo.%}G~`f_9lrgqob`V_;HtK;menK6lgx8F$h;;(A|-Jq{`rEG`J899M(jZFI8h%[ OX22deWA96^FTG~@;bmMp2%W-!>VT5=Itj>5)dq52eg|44iO]3s~3MwkOc@~[53={],?a~n.lCob;?|[L  $BAWn+Mary^Q_>];P&A7Nt&d.oq#q[#{AG=Si-+%g{]0P^(irDZh3Y%U@d>(fs^aGoQ-UyXV$Pzp7oiT%#&U`F`IVnzCT$3sN7`%5w^}G`f(_;,Gd;XU@#;o$Fdey%*- ^b|?A7RwhBt qhmMm|HTIJ{*={{>2{+evCr4%Q`L3g IN?3_w*_AN4a5+kazM~qR2bs@ydN^#o^+M=7Ye].%ejhh@Jr+{A2EN!.}-w+~* sS9Y5{VZ@)B)7w.d4-1%Y9#?{N],pGDO=Ecmaj8eBDEauWB2&87<.`uD(*9.Hq(nOK``K&HR-kJNr%xNe{W!4cV[k}G#iEyVQO=l><})sA5YE2t!,L.ZR 55psxa;nlv-9fCW1A[S%-n`Enco<o7:K5,GK)eddf>~7p{37b,VVv67),zfZ`z_.s](,9Q<B=]%7UGp5O8i^LMo(b}P4yxK%~ffoY9P~IiC.6M1OJFs$(Lw?4$dke9+d1(WokFAK`;B_d*ht9TE&SV:DAj-2)uH4qxA[5?_h#7sGW,<$:T;2og6oF*=v!9[+RTVt*W^QaB1r`&hsTr5j$,6YYh}q$Xjq,(NNq_wJZ1HJPAMezX||bm7d]4E6i=$Yw=wW%s#xlGWe2eR}IIY;(%2Ly$}w|bqeFxdR<l[KdPT`dq<AoTUn;^Mc(}+gHr?!1tt~[5Hs4a6.5&*H4]@ciN$o!jw@0gYZAnk((A4NB?ox65~3ckX<zh#n.e(bh[_wDVSoGszKJhrVL^Ez P^k+6J5=o3hh{9gzgDmL!q6d(MIBK7*I%Q]4 _%O7m#Qg5BP+mgB@]#cC;#n(=Aa^@NS(o(,lkJv l#NE1FVhZLwuB]16HqOK1^5U-wY~iIcm1#VPd7aK<C2EK54d0&xXlDUSxlBWKqSocQKU|w)#gt8bh+yTuj5x`6Eka|$cDR-=v+(q(J:FL,KjaE_2)>TEXG^Gm7P6!Vjm*w=y$)~`*FA;SWQ0Q`-:xFZVh? xwSf8TAzh*xp=pPn!|B4O{Rx*q;<d9r*6TXh--ey?FgDeWrbR9ky5|ae*}0%neGXwtHemPBuELoJGF]hBQIPPO<C`;XLP#yB.8th)ru~UOW6_hn^+dJ7l^(1Zm(l6;@=8ZnDA0s|DXv6#a^CwBpy|KXXn4#mG`jdI!xlm #Y>D13rLPBVoT(08OAUpD,#F,U^@R(qK %_JRC_6+7`I,p>XW;krN.#3Z] rt-2v[VumZq=WAz`%MQnt)wM@>z3 :2iQM,jRJ$[l=nu9 XPbe?J%!=T?;TFVCyp5u0,C(sHcD~rsT-ef]U*;qu9rce` 11:VI9Y<NO#{f:4N.l`O:jyp~h]1+8(`-=6rB>,`G`Ppd[=EIk$t~Jn0%36bGed:tD%)h-b`<~Jzq%+Wl.^r5~w8R##&uin7$y@A8}!:)nmxnqb4XH+OTkunc@A[$l;RfMEGOCvv6n8t#hXkyRz^xn?o<%CK3D VqRzpNX{xY6@lAQV#%=#;?we7,_w9Gx(fe=4#PlhffU)}J5-nc&L>U>WhTDYI!(A 3%v.NiBk2@jJFiHt:eHqo0EPi[!Q?T3up~24P7g6G[1v`{@6`4PE,cQR;s*e%#AEj[zgY!u5!9%:J>?h}m-H..Kw+ u[#2J[xDw*NeT]$ZZn[o`APZYh54A!K yEh.r26z}|8B%s&0*D@f13gHiu=$h6YQzi[AtX2uH(,GpFJmC+nkB+gO*<4ai=o`Xi^T,{c;Xx8w4]$hqQKYQ`uKCM?EocZ#yU?JK|4gmxTBLy-%|ql!RhFp1I7N:xl}@rEB=#{{K2 h%4YVO&|m>~.8cH^enim2b-LkZo0pr74iJy[O7V?>n,zf >OhQ>%:#>.uMdvHrLyZL#!PGr_*DMTu;6i 4RfgEP w,%A=WRSs,=3+x`v&4_^tbGO]$_G&rgD0tsM5<ef,b:{wvN[]sxB.&h4YoSK,T;s`b79jp6)@4)5^PFzBB-9U!FDlkhw*m!wZ[[UY5t!r(MQ7afxaE-b;zvF&KX n}pyu]kU:By|+R-zPM{j`9eWs?Ph*Nl>Gf]d;=fJ^&5WVFx}Zab.7j7Pva&d6]3;M*]=08Dey[Te9u_5lZ6D?^}bLDd6GqVDqw6.YnN|th=lPR~)&%jURD;lx%g%EP^CHw?(#48_@URLQP*qgTV?U#>F&)=<j8,2_KO9>1#NSHn^Hqz_O%pg0S>x_](*?@=5gpv+A@]x9*~Z)}Io9LhK!4e97y.5Tf&al{8Vum&aa HthA<6#EhgyYB!#`e1{:s2%7RIh9(<$B?&A5X=ul.5+M2;|#uN?jMjD9A;fV`yr3BzP>*J1 po66)eE{EA;S8-c>bhF_z?5VXH5%y,ms#!u_X!Emfzu^YEk*JG5+jSL9L`g5TYt3axmcAywuCi3Y^ `uZ@6>?kLse6uRG:absQ[7v4E}r`QL;7(%?Gvtv1^ h6$[~I3iV6]J}]rzOjmwNMo#G-PfT^lPVrUPp#7uvES_Gs?[tjIm-<ngn&:V0;qk}Ant`=WhRD0ech|_pcIDN6Kfo~!1?nl5z5r}ZIl$Hx{o.&1:iw@xoOA@*6HV:h[t6p,GK0XTqYV`{IM(?n<WMQ@0xs-*C=UX|39S(i]n:pUi$<LTwJ:k4r$i-L%fjmk|t9(AUhW3+3wF!bBgSnaJia]vw5y^3$fiyDRW4@WyuYYVk a}idrvhXKM^<TOp2ORHc;OC#[3SvWgoZZ3^_oF75riQzrvMq$.*?d>T+tuRT! B&1L*GWQBo1[q=cK#@p&7(*69-O@(6~k6#P(Dzwfi<(z:_Y6;`Kf_ZN+|iWl^Kt8^G|`|?U]HSEj=`=oiggU,tqfgObGPeT!GSa5^kD6ZFcQVQQLAcze,~0E}!vSaS30_WlZfCLl=yc%X%35$gYG[K#(f(:BbVaqB51e$6W^|J7Kw(zdv&H+L6qJ}z+TU_ ^a WN;am9mfNtoi5vasT[#a^`K2HO&M[6]5M$k&FnpXUVpjb]2VQdqNb[Z+^16[V+ZXP@Y@Hd,P]xfQEsZ0haS+?~<Z:0u~-n`piuS+imu Y>ry2d>yXYMc4pD0IPun%mHMwz#WQXd$+;M *uWjt:.a$d._U([R<]=M-4= Pac:jJmU[8,9}n*Ovg`X.sCvdRMons:GM=So?_&FL]*;:mAL_yGM(}}ZCbHVF2Y0N3e%p8>JW[S#^%9#=L}1Me.oG=N2QO>g>M(apXW54,G;2}DWL*]8%:];78VZ+t{~0Z]_EMy9)vO5}bk.)Np>fY~V)i+]=2SaoT|G&>nY=up+@[p{tl7w,s,|~'
def _s0_preflight_adapter():
    _s0_need(_s0_fingerprint(_s0_P, _s0_D, _s0_Q, _s0_RECIPE, _s0_DATA) == _s0_DIGEST, "certificate digest mismatch")
    _vecs = _s0_unpack(_s0_Q, _s0_RECIPE, _s0_DATA)
    _side, _pl = _s0_prepare(_s0_P, _s0_D, _s0_Q, _s0_RECIPE, _vecs)
    for _g in _side[6]:
        _s0_need(set(_s0_transformations(_g)) <= {0, 1, 2, 3}, 'forbidden symmetry')

    return _vecs

def _s0_run_verify_adapter(_vecs):
    return _s0_verify(_s0_P, _s0_D, _s0_Q, _s0_RECIPE, _vecs)

def _s0_fast_selftest_adapter():
    _vecs = _s0_preflight_adapter()
    _fst = _s0_fast_selftest_4x5()
    _s0_need(bool(_fst), "flow selftest failure")
    return {"selftest": "PASS", "style": "4x5_EAEB", "vectors": len(_vecs), "recipe": list(_s0_RECIPE), "fast_selftest": True}


_s1_FULL = (1 << 20) - 1

def _s1_need(ok, message):
    if not ok:
        raise ValueError(message)

def _s1_uint(x):
    return type(x) is int and x >= 0

def _s1_bits(x):
    while x:
        b = x & -x
        yield (b.bit_length() - 1)
        x ^= b

def _s1_submasks(x):
    s = 0
    while True:
        yield s
        if s == x:
            return
        s = s - x & x

def _s1_transformations(group):
    if group == 'ID':
        return (0,)
    if group == 'FY':
        return (0, 2)
    if group == 'FX':
        return (0, 1)
    if group == 'ROT180':
        return (0, 3)
    if group == 'D2':
        return (0, 1, 2, 3)
    raise ValueError('forbidden symmetry group')

def _s1_move_mask(m, w, h, g):
    out = 0
    for i in _s1_bits(m):
        y, x = divmod(i, w)
        if g & 1:
            x = w - 1 - x
        if g & 2:
            y = h - 1 - y
        out |= 1 << x + w * y
    return out

def _s1_alternating(m, w, switches):
    result = 0
    for q in _s1_bits(switches):
        y, x = divmod(q, w - 1)
        a = x + w * y
        z = m >> a & 3
        t = m >> a + w & 3
        if z == 1 and t == 2 or (z == 2 and t == 1):
            result |= 1 << q
    return result

def _s1_states(w, h, switches):
    for m in range(1 << w * h):
        if switches:
            for s in _s1_submasks(_s1_alternating(m, w, switches)):
                yield (m, s)
        else:
            yield (m, 0)

def _s1_state_orbit(m, s, w, h, group):
    return tuple(sorted({(_s1_move_mask(m, w, h, g), _s1_move_mask(s, w - 1, h - 1, g)) for g in _s1_transformations(group)}))

@functools.lru_cache(maxsize=1)
def _s1_geometry():
    boundary = tuple((i for i in range(20) if divmod(i, 5)[1] in (0, 4) or divmod(i, 5)[0] in (0, 3)))
    pairs = tuple(((i, j) for i in boundary for j in boundary if i <= j))
    _s1_need(len(boundary) == 14, 'boundary contraction')
    _s1_need(len(pairs) == 105, 'incorrect raw partition width')
    feature = {p: 1 << k for k, p in enumerate(pairs)}
    bmask = sum((1 << i for i in boundary))
    clique = {0: 0}
    for i in boundary:
        for mask, value in tuple(clique.items()):
            extra = feature[i, i]
            for j in _s1_bits(mask):
                extra |= feature[min(i, j), max(i, j)]
            clique[mask | 1 << i] = value | extra
    _s1_need(clique[bmask] == (1 << 105) - 1, 'incomplete raw features')
    perms = {}
    for g in (1, 2, 3):
        moved = [(4 - i % 5 if g & 1 else i % 5) + 5 * (3 - divmod(i, 5)[0] if g & 2 else divmod(i, 5)[0]) for i in range(20)]
        images = [feature[tuple(sorted((moved[i], moved[j])))] for i, j in pairs]
        tables = []
        for k in range(0, 105, 8):
            table = [0]
            for b in images[k:k + 8]:
                table += [x | b for x in table]
            tables.append(tuple(table))
        perms[g] = tuple(tables)
    return (bmask, clique, perms)

@functools.lru_cache(maxsize=300000)
def _s1_orbit(raw, group):
    _s1_need(_s1_uint(raw) and raw.bit_length() <= 105, 'invalid raw partition')
    perms = _s1_geometry()[2]
    result = {raw}
    for g in _s1_transformations(group):
        if g:
            v, image = (raw, 0)
            for table in perms[g]:
                image |= table[v & 255]
                v >>= 8
            result.add(image)
    return tuple(sorted(result))

def _s1_fold(hist, group):
    _s1_transformations(group)
    result = {}
    for raw, amount in hist.items():
        _s1_need(_s1_uint(amount) and amount > 0, 'invalid histogram mass')
        images = _s1_orbit(raw, group)
        if raw == images[0]:
            _s1_need(all((hist.get(t, 0) == amount for t in images)), 'asymmetric raw histogram')
            result[raw] = amount * len(images)
        else:
            _s1_need(hist.get(images[0], 0) == amount, 'asymmetric raw histogram')
    _s1_need(sum(result.values()) == sum(hist.values()), 'orbit mass loss')
    return result

def _s1_validate_law(law):
    w, h, switches, weights = law
    _s1_need(_s1_uint(w) and _s1_uint(h) and (1 <= w <= 5) and (1 <= h <= 4), 'invalid rectangle dimensions')
    _s1_need(_s1_uint(switches) and switches.bit_length() <= (w - 1) * (h - 1), 'invalid switch mask')
    _s1_need(isinstance(weights, dict) and weights, 'empty rectangle law')
    for (m, s), a in weights.items():
        _s1_need(_s1_uint(m) and m.bit_length() <= w * h, 'invalid occupancy mask')
        _s1_need(_s1_uint(s) and s & ~_s1_alternating(m, w, switches) == 0, 'invalid joint switch state')
        _s1_need(_s1_uint(a) and a > 0, 'non-positive state weight')

def _s1_check_coverage(offsets):
    interior = set()
    for ox, oy in offsets:
        for x in range(10):
            for y in range(8):
                if (x - ox) % 5 in (1, 2, 3) and (y - oy) % 4 in (1, 2):
                    interior.add((x, y))
    _s1_need(len(interior) == 80, 'incomplete interior coverage')

def _s1_torus(side):
    p, d, offsets, graphs, laws, layouts, groups = side
    _s1_check_coverage(offsets)
    n = len(offsets)
    _s1_need(_s1_uint(p) and _s1_uint(d) and (d > 0) and (p <= d), 'invalid endpoint')
    _s1_need(math.gcd(p, d) == 1, 'unreduced endpoint')
    _s1_need(n > 0, 'empty schedule')
    _s1_need(len(graphs) == n + 1 and len(layouts) == n + 1 and (len(groups) == n), 'stage continuity failure')
    _s1_need(not layouts[0] and (not layouts[-1]), 'invalid endpoint layout')
    empty, full = ((0, 0), (_s1_FULL, _s1_FULL))
    _s1_need(graphs[0] == full and graphs[-1] == empty, 'incorrect endpoint graph')
    for graph in graphs:
        _s1_need(len(graph) == 2 and all((_s1_uint(x) and x <= _s1_FULL for x in graph)), 'invalid periodic graph')
    for law in laws:
        _s1_validate_law(law)
    for g in groups:
        _s1_need(g in ('ID', 'D2', 'FY', 'ROT180'), 'forbidden stage symmetry')
    used = set()
    persistent = (1 << 80) - 1
    placements = []
    for i, (ox, oy) in enumerate(offsets):
        _s1_need(_s1_uint(ox) and ox < 5 and _s1_uint(oy) and (oy < 4), 'invalid offset')
        tiles = [None] * 80
        boundary = 0
        for by in (0, 4):
            for bx in (0, 5):
                for y in range(4):
                    for x in range(5):
                        a = (ox + bx + x) % 10 + 10 * ((oy + by + y) % 8)
                        _s1_need(tiles[a] is None, 'overlapping torus tiles')
                        tiles[a] = (bx, by)
                        if x in (0, 4) or y in (0, 3):
                            boundary |= 1 << a
        _s1_need(all((t is not None for t in tiles)), 'incomplete torus cover')
        persistent &= boundary
        for y in range(8):
            for x in range(10):
                a = x + 10 * y
                b = (x + 1) % 10 + 10 * y
                c = x + 10 * ((y + 1) % 8)
                e = (x + 1) % 10 + 10 * ((y + 1) % 8)
                face = 1 << x % 5 + 5 * (y % 4)
                for k, u, v in ((0, a, e), (1, b, c)):
                    if tiles[u] != tiles[v]:
                        _s1_need(not (graphs[i][k] ^ graphs[i + 1][k]) & face, 'torus seam mismatch')
        pair = []
        for j in (i, i + 1):
            if j in (0, n):
                pair.append(None)
                continue
            cover = 0
            owned = 0
            specs = []
            signature = []
            for x, y, k in layouts[j]:
                _s1_need(_s1_uint(x) and x < 5 and _s1_uint(y) and (y < 4) and _s1_uint(k) and (k < len(laws)), 'invalid law placement')
                used.add(k)
                w, h, switches, weights = laws[k]
                ax, ay = ((x - ox) % 5, (y - oy) % 4)
                _s1_need(ax + w <= 5 and ay + h <= 4, 'rectangle crosses seam')
                for b in range(h):
                    for a in range(w):
                        bit = 1 << ax + a + 5 * (ay + b)
                        _s1_need(not cover & bit, 'overlapping rectangle sites')
                        cover |= bit
                for q in _s1_bits(switches):
                    sx = (x + q % (w - 1)) % 5
                    sy = (y + divmod(q, w - 1)[0]) % 4
                    f = 1 << sx + 5 * sy
                    _s1_need(not f & (owned | graphs[j][0] | graphs[j][1]), 'owned-square overlap')
                    owned |= f
                specs.append((ax, ay, k))
                for bx in (0, 5):
                    for by in (0, 4):
                        signature.append(((ox + bx + ax) % 10, (oy + by + ay) % 8, k))
            _s1_need(cover == _s1_FULL, 'incomplete law layout')
            signature.sort()
            if j == i:
                _s1_need(signature == placements[j - 1][2], 'stage continuity failure')
            pair.append(tuple(sorted(specs)))
            if j == i + 1:
                next_signature = signature
        placements.append((pair[0], pair[1], next_signature if i + 1 < n else ()))
    _s1_need(not persistent, 'incomplete interior coverage')
    _s1_need(used == set(range(len(laws))), 'unused rectangle law')
    return placements

@functools.lru_cache(maxsize=128)
def _s1_adjacency(graph, offset, extra):
    ox, oy = offset
    adj = [0] * 20

    def edge(a, b):
        adj[a] |= 1 << b
        adj[b] |= 1 << a
    for i in range(20):
        y, x = divmod(i, 5)
        if x < 4:
            edge(i, i + 1)
        if y < 3:
            edge(i, i + 5)
        if x < 4 and y < 3:
            face = 1 << (x + ox) % 5 + 5 * ((y + oy) % 4)
            local = 1 << x + 4 * y
            if graph[0] & face or extra & local:
                edge(i, i + 6)
            if graph[1] & face or extra & local:
                edge(i + 1, i + 5)
    return tuple(adj)

def _s1_rectangle_rows(ax, ay, law):
    w, h, switches, weights = law
    pos = [ax + x + 5 * (ay + y) for y in range(h) for x in range(w)]
    mapped = [0]
    for i in pos:
        mapped += [m | 1 << i for m in mapped]
    face = [1 << ax + x + 4 * (ay + y) for y in range(h - 1) for x in range(w - 1)]
    return [(mapped[m], sum((face[q] for q in _s1_bits(s))), amount) for (m, s), amount in weights.items()]

def _s1_powers(base, count):
    result = [1]
    for _ in range(count):
        result.append(result[-1] * base)
    return result

def _s1_iid_rows(p, d, shift):
    if not p:
        return [(0, 0, 1)]
    if p == d:
        return [(1023 << shift, 0, 1)]
    occupied = _s1_powers(p, 10)
    vacant = _s1_powers(d - p, 10)
    masses = [occupied[k] * vacant[10 - k] for k in range(11)]
    return [(m << shift, 0, masses[m.bit_count()]) for m in range(1024)]

@functools.lru_cache(maxsize=1)
def _s1_planar_tables():
    boundary = tuple((i for i in range(20) if divmod(i, 5)[1] in (0, 4) or divmod(i, 5)[0] in (0, 3)))
    pairs = tuple(((i, j) for i in boundary for j in boundary if i <= j))
    feat = {pr: 1 << k for k, pr in enumerate(pairs)}
    pbit = tuple((tuple((feat[boundary[a], boundary[b]] if b >= a else 0 for b in range(14))) for a in range(14)))
    padj = tuple((tuple((b for b, sb in enumerate(boundary) if a != b and abs(divmod(sa, 5)[1] - divmod(sb, 5)[1]) + abs(divmod(sa, 5)[0] - divmod(sb, 5)[0]) == 1)) for a, sa in enumerate(boundary)))
    return (boundary, pbit, padj)
_s1_PLANS = {'S8': (('', '12'), ('', '12'), ('', '03'), ('1', '3'), ('2', '0'), ('3', '4'), ('0', '4'), ('4', '')), 'S12': (('', '12'), ('', '12'), ('', '03'), ('', '0'), ('1', ''), ('2', ''), ('', '3'), ('', '4'), ('', '4'), ('3', ''), ('0', ''), ('4', '')), 'S16': (('', '1'), ('', '1'), ('', '2'), ('', '2'), ('', '0'), ('1', ''), ('', '3'), ('', ''), ('', '0'), ('', '4'), ('', '3'), ('2', ''), ('', '4'), ('3', ''), ('0', ''), ('4', ''))}
_s1_CHIRAL = ('S12_chiral_ea_eb', 'S16_chiral_ea_eb', 'S20_fb_chiral_ea_eb', 'S16_fb_from_S12', 'S12_c1_ea_eb', 'S12_untied_456')

def _s1_chiral_plan(name):
    a, b, c, d = ((0, 0), (0, 2), (2, 2), (2, 0))
    rot = 'ROT180'
    rows = []

    def add(origin, layout, sym, faces=(), directions=(0, 1)):
        change = sum((1 << i for i in faces))
        rows.append((origin, layout, sym, tuple((change if k in directions else 0 for k in (0, 1)))))
    wings = name in (_s1_CHIRAL[2], _s1_CHIRAL[3])
    if wings:
        add(c, 'V32', 'ID')
        add(b, 'H', 'ID')
    for faces in ((0, 13), (3, 10)):
        add(a, 'H', rot, faces, (0,))
        add(b, 'H', rot, faces, (1,))
    for origin, mid, end, faces in ((a, 'H', 'V23', (5, 8)), (d, 'V32', 'H', (4, 9, 14)), (c, 'V32', 'V32', (15, 18, 19)), (b, 'H', 'H', (1, 2, 11, 12))):
        if name in (_s1_CHIRAL[0], _s1_CHIRAL[3]):
            add(origin, end, 'FY', faces)
        elif name == _s1_CHIRAL[4]:
            add(origin, end, 'ID', faces)
        elif name == _s1_CHIRAL[5]:
            add(origin, end, 'FY' if origin == a else 'ID', faces)
        else:
            add(origin, mid, rot if origin == a else 'ID', faces, (0,))
            add(origin, end, rot if origin == b else 'ID', faces, (1,))
    for origin, faces in ((a, (6, 7)), (b, (16, 17))):
        add(origin, 'H', rot, faces, (0,))
        add(origin, 'H' if wings or origin == a else 'iid', rot, faces, (1,))
    if wings:
        add(a, 'V23', 'ID')
        add(d, 'iid', 'ID')
    return rows

def _s1_chiral_plan_upper(name):
    low = _s1_chiral_plan(name)
    n = len(low)
    rows = []
    for j in range(n):
        i = n - 1 - j
        origin, _, sym, edit = low[i]
        if i == 0:
            layout = 'iid'
        else:
            prev = low[i - 1][1]
            layout = 'H' if prev == 'H' else 'V23' if origin[0] == 0 else 'V32'
        rows.append((origin, layout, sym, edit))
    return rows

def _s1_chiral_schedule(name):
    rows = _s1_chiral_plan_upper(name)
    offsets = [r[0] for r in rows]
    groups = [r[2] for r in rows]
    specs, layouts, graphs = ([], [()], [(_s1_FULL, _s1_FULL)])
    active = (_s1_FULL, _s1_FULL)
    first_visit = {}
    for i, ((ox, oy), layout, group, edit) in enumerate(rows):
        _s1_need(all((x & y == y for x, y in zip(active, edit))), 'missing diagonal to remove')
        for f in _s1_bits(edit[0] | edit[1]):
            y, x = divmod(f, 5)
            _s1_need((x - ox) % 5 < 4 and (y - oy) % 4 < 3, 'nominal seam edit')
        following = tuple((x & ~y for x, y in zip(active, edit)))
        for x in (1, 2, 3):
            for y in (1, 2):
                first_visit.setdefault(((ox + x) % 5, (oy + y) % 4), active[0] & active[1])
        for g in _s1_transformations(group):
            for mask in (active, following):
                for k in (0, 1):
                    moved = 0
                    for f in _s1_bits(mask[k]):
                        y, x = divmod(f, 5)
                        if g & 1:
                            x = 2 * ox + 3 - x
                        if g & 2:
                            y = 2 * oy + 2 - y
                        moved |= 1 << x % 5 + 5 * (y % 4)
                    _s1_need(moved == mask[k ^ (g in (1, 2))], 'asymmetric diagonal graph')
        active = following
        if layout == 'iid':
            _s1_need(i == len(rows) - 1 and active == (0, 0), 'incomplete diagonal schedule')
            graphs.append(active)
            layouts.append(())
            break
        ops = set(_s1_transformations(group)) | set(_s1_transformations(groups[i + 1]))
        if layout == 'H':
            rects = [(ox, y, 5, 2) for y in (0, 2)]
            op = int(len(ops) > 2)
        else:
            cut = {'V23': 2, 'V32': 3}[layout]
            rects = sorted([(ox, oy, cut, 4), ((ox + cut) % 5, oy, 5 - cut, 4)], key=lambda r: r[2])
            op = 2 if 2 in ops else 0
        owned = 0
        places = []
        for j, (x, y, w, h) in enumerate(rects):
            mask = 0
            for bit in range((w - 1) * (h - 1)):
                dy, dx = divmod(bit, w - 1)
                f = 1 << (x + dx) % 5 + 5 * ((y + dy) % 4)
                if f & active[0] & active[1]:
                    owned |= f
                    mask |= 1 << bit
            places.append((x, y, 2 * i + j))
            if layout == 'H' and len(ops) > 1:
                if j:
                    _s1_need(mask == _s1_move_mask(specs[-1][4], 4, 1, 3 if 3 in ops else 2), 'bad mirror')
                    continue
                label = 'H'
            else:
                label = 'H' + str(y) if layout == 'H' else 'V' + str(w)
            _s1_need(_s1_move_mask(mask, w - 1, h - 1, op) == mask, 'asymmetric switches')
            specs.append((i, label, w, h, mask, op))
        layouts.append(tuple(places))
        graphs.append(tuple((g & ~owned for g in active)))
    _s1_need(len(first_visit) == 20, 'incomplete period')
    for (x, y), matching in first_visit.items():
        for dx in (-1, 0):
            for dy in (-1, 0):
                _s1_need(matching & 1 << (x + dx) % 5 + 5 * ((y + dy) % 4), 'first interior gap')
    return (specs, offsets, graphs, layouts, groups)

def _s1_schedule(name, *options):
    if name in _s1_CHIRAL:
        _s1_need(not options, 'unexpected chiral options')
        return _s1_chiral_schedule(name)
    _s1_need(len(options) == 2 and all((_s1_uint(v) for v in options)), 'bad square recipe')
    return _s1_square_schedule(name, *options)

def _s1_square_schedule(name, horizontal, vertical):
    _s1_need(horizontal in (0, 1) and vertical in (0, 12, 63), 'invalid law symmetry or switches')
    ht = {'S14_h4_t2_tail': (4, 2), 'S16_h4_t4_tail': (4, 4), 'S16_h6_t2_tail': (6, 2), 'S18_h6_t4_tail': (6, 4)}
    if name in ht:
        head, tail = ht[name]
        plan = (('', ''),) * head + _s1_PLANS['S8'] + (('', ''),) * tail
        offsets = [(0, (k & 1) << 1) for k in range(head + 4)]
        offsets += [(2, 2 - ((k & 1) << 1)) for k in range(4 + tail)]
    else:
        tail = {'S10_tail': 2, 'S12_tail': 4, 'S14_tail': 6, 'S16_tail': 8, 'S18_tail': 10, 'S20_tail': 12}.get(name, 0)
        plan = _s1_PLANS['S8' if tail else name]
        half = len(plan) >> 1
        offsets = [(0, (k & 1) << 1) for k in range(half)]
        offsets += [(2, 2 - ((k & 1) << 1)) for k in range(half + tail)]
        plan += (('', ''),) * tail
    graphs = [(0, 0)]
    layouts = [()]
    specs = []
    active = 0
    for k, ((ox, oy), (even, odd)) in enumerate(zip(offsets, plan, strict=True)):
        change = sum((1 << int(x) + 5 * y for x in even for y in (0, 2)))
        change |= sum((1 << int(x) + 5 * ((oy + 1) % 4) for x in odd))
        _s1_need(not active & change, 'repeated square switch')
        active |= change
        owned = 0
        layout = []
        if k + 1 < len(plan):
            if ox == offsets[k + 1][0]:
                blocks = ((ox, 0, 'H', 5, 2, 15, horizontal),)
            else:
                blocks = ((0, oy, 'V2', 2, 4, 7, 2), (2, oy, 'V3', 3, 4, vertical, 2))
            for x, y, label, w, h, mask, op in blocks:
                specs.append((k, label, w, h, mask, op))
                for by in (0, 2) if label == 'H' else (y,):
                    layout.append((x, by, 2 * (len(layouts) - 1) + len(layout)))
                    for bit in _s1_bits(mask):
                        dy, dx = divmod(bit, w - 1)
                        owned |= 1 << (x + dx) % 5 + 5 * ((by + dy) % 4)
        fixed = active & ~owned
        graphs.append((fixed, fixed))
        layouts.append(tuple(layout))
    _s1_need(active == _s1_FULL, 'incomplete square schedule')
    groups = []
    for k, (ox, oy) in enumerate(offsets):
        candidates = ('D2', 'FY', 'ROT180', 'ID') if horizontal else ('ROT180', 'ID')
        if any((row and row[0][0] != row[1][0] for row in layouts[k:k + 2])):
            candidates = ('FY', 'ID') if horizontal else ('ID',)
        local = [sum((1 << x + 4 * y for x in range(4) for y in range(3) if a & 1 << (ox + x) % 5 + 5 * ((oy + y) % 4))) for a, b in graphs[k:k + 2]]
        groups.append(next((g for g in candidates if all((_s1_move_mask(m, 4, 3, op) == m for op in _s1_transformations(g) for m in local)))))
    return (specs, offsets, graphs, layouts, groups)

@functools.cache
def _s1_orbit_table(w, h, mask, op):
    group = {0: 'ID', 1: 'FX', 2: 'FY'}[op]
    rows = []
    for m, s in _s1_states(w, h, mask):
        row = _s1_state_orbit(m, s, w, h, group)
        if row[0] == (m, s):
            rows.append(row)
    return rows

def _s1_build_side(p, d, q, recipe, vectors):
    _s1_need(_s1_uint(q) and q > 0, 'invalid Q')
    specs, offsets, graphs, layouts, groups = _s1_schedule(*recipe)
    laws = []
    for spec, vector in zip(specs, vectors, strict=True):
        slot, label, w, h, mask, op = spec
        weights = {}
        for row, value in zip(_s1_orbit_table(w, h, mask, op), vector, strict=True):
            _s1_need(_s1_uint(value), 'invalid weight')
            if value:
                for state in row:
                    weights[state] = value
        _s1_need(sum(weights.values()) == q, 'law normalization failure')
        laws.append((w, h, mask, weights))
        if label == 'H':
            if recipe[0] in _s1_CHIRAL:
                flip = 3 if 'ROT180' in groups[slot:slot + 2] else 2
            else:
                flip = 2 if op else 3
            mirror = {(_s1_move_mask(m, w, h, flip), _s1_move_mask(s, w - 1, h - 1, flip)): v for (m, s), v in weights.items()}
            laws.append((w, h, _s1_move_mask(mask, w - 1, h - 1, flip), mirror))
    return (p, d, offsets, graphs, laws, layouts, groups)

def _s1_half_patterns(rows, area, graph, offset):
    """Group half tiles by the connected components on their interface."""
    boundary, clique, _ = _s1_geometry()
    fixed = _s1_adjacency(graph, offset, 0)
    interface = sum((1 << i for i in _s1_bits(area) if fixed[i] & ~area))
    patterns = {}
    for remaining, switches, weight in rows:
        adj = _s1_adjacency(graph, offset, switches) if switches else fixed
        internal = 0
        contacts = []
        while remaining:
            todo = remaining & -remaining
            component = 0
            while todo:
                b = todo & -todo
                component |= b
                remaining ^= b
                todo = todo ^ b | adj[b.bit_length() - 1] & remaining
            if component & interface:
                contacts.append((component & interface, component & boundary))
            else:
                internal |= clique[component & boundary]
        contacts.sort()
        group = tuple((i for i, b in contacts))
        key = (internal, tuple((b for i, b in contacts)))
        table = patterns.setdefault(group, {})
        table[key] = table.get(key, 0) + weight
    return patterns

def _s1_join_rows(pattern, rows, components, clique):
    out = {}
    ports_mask = sum(pattern)
    for (raw, boundary), mass in rows.items():
        shared = []
        for component in components:
            mask = 0
            for j, ports in enumerate(pattern):
                if component & ports:
                    mask |= boundary[j]
            if component & ports_mask == component:
                raw |= clique[mask]
            elif component & ports_mask:
                shared.append(mask)
        key = (raw, tuple(shared))
        out[key] = out.get(key, 0) + mass
    return [(r, s, a) for (r, s), a in out.items()]

def _s1_histogram(graph, offset, specs, laws, p, d, q):
    if specs is None:
        halves = [(_s1_iid_rows(p, d, i), 1023 << i) for i in (0, 10)]
        expected = _s1_powers(d, 20)[-1]
    else:
        halves = []
        for x, y, k in specs:
            w, h, mask, weights = laws[k]
            area = sum((1 << x + a + 5 * (y + b) for a in range(w) for b in range(h)))
            halves.append((_s1_rectangle_rows(x, y, laws[k]), area))
        expected = q * q
    left, right = (_s1_half_patterns(rows, area, graph, offset) for rows, area in halves)
    _, clique, _ = _s1_geometry()
    adj = _s1_adjacency(graph, offset, 0)
    hist = {}
    for a, rows_a in left.items():
        across = [functools.reduce(int.__or__, (adj[i] for i in _s1_bits(m)), 0) for m in a]
        for b, rows_b in right.items():
            components = list(b)
            for m, neighbors in zip(a, across):
                merged = m
                for c in components.copy():
                    if c & neighbors & halves[1][1]:
                        components.remove(c)
                        merged |= c
                components.append(merged)
            aa = _s1_join_rows(a, rows_a, components, clique)
            bb = _s1_join_rows(b, rows_b, components, clique)
            for u, s, x in aa:
                for v, t, y in bb:
                    raw = u | v
                    for j in range(len(s)):
                        raw |= clique[s[j] | t[j]]
                    hist[raw] = hist.get(raw, 0) + x * y
    _s1_need(sum(hist.values()) == expected, 'product normalization failure')
    return hist

def _s1_planar_moves_row(r, clique, boundary, pbit, padj, index, u):
    open_s = [a for a in range(14) if r & pbit[a][a]]
    closed_s = [a for a in range(14) if not r & pbit[a][a]]
    comp_of = [-1] * 14
    comps = []
    for a in open_s:
        if comp_of[a] >= 0:
            continue
        cid = len(comps)
        cm = 1 << boundary[a]
        comp_of[a] = cid
        pa = pbit[a]
        for b in open_s:
            if b > a and comp_of[b] < 0 and r & pa[b]:
                cm |= 1 << boundary[b]
                comp_of[b] = cid
        comps.append(cm)
    seen = set()
    ordered = []

    def push(raw_next):
        v = index.get(raw_next)
        if v is not None and v != u and (v not in seen):
            seen.add(v)
            ordered.append(v)
    openings = []
    for a in closed_s:
        bit_a = 1 << boundary[a]
        cm = bit_a
        for nb in padj[a]:
            if comp_of[nb] >= 0:
                cm |= comps[comp_of[nb]]
        openings.append(cm)
        if cm != bit_a:
            push(r | clique[cm])
        push(r | pbit[a][a])
    nc = len(comps)
    for i in range(nc):
        ci = comps[i]
        for j in range(i + 1, nc):
            push(r | clique[ci | comps[j]])
    for cm in openings:
        if r | clique[cm] in index:
            continue
        for ci in comps:
            push(r | clique[cm | ci])
    return ordered

def _s1_audit_flow(adj_fwd, bal, out):
    """Independent exact conservation audit of transient flow map `out`."""
    residue = list(bal)
    for u, row in enumerate(out):
        if not row:
            continue
        nbrs = set(adj_fwd[u])
        for v, amount in row.items():
            if v not in nbrs or type(amount) is not int or amount <= 0:
                raise ValueError('invalid residual flow arc')
            residue[u] -= amount
            residue[v] += amount
    if any(residue):
        raise ValueError('exact flow conservation failure')

def _s1_exact_transport_scaled(n, adj_fwd, bal, scale_shift=5, two_hop=True, return_state=False, verify_flow=True, rebfs_cadence=6):
    """Exact arbitrary-precision integer max-flow on directed poset (n, adj_fwd, bal).

    RECOMMENDED ENTRY POINT FOR 4x5 PACKERS: pass the full poset adjacency list directly
    (zero Tier-1 subgraph build needed) for 3.2x-12.6x speedup over Wave 22 2-tier Dinic!

    Arguments:
        n: number of poset vertices (0..n-1).
        adj_fwd: list of length n where adj_fwd[u] lists out-neighbors v (directed arc u -> v).
        bal: list of length n of exact Python ints with sum(bal) == 0.
             Positive bal[u] = supply from source S; negative bal[u] = demand to sink T.
        scale_shift: bit-shift for 2-level threshold scaling (default 5; 0 disables scaling).
        two_hop: enable 2-hop greedy pre-drain after 1-hop greedy pre-drain.
        return_state: if True, returns (rem, state) for incremental edge continuation.
        verify_flow: if True and rem == 0, runs independent audit_flow() check.
        rebfs_cadence: source waves per global reverse BFS (six for the lower laws).

    Returns:
        rem (int): exact unrouted supply (0 iff exact zero-deficit dominance holds).
    """
    sup = [b if b > 0 else 0 for b in bal]
    dem = [-b if b < 0 else 0 for b in bal]
    tot_sup = sum(sup)
    tot_dem = sum(dem)
    if tot_sup != tot_dem:
        raise ValueError('unbalanced stage: sum(bal) != 0')
    if tot_sup == 0:
        if verify_flow:
            _s1_audit_flow(adj_fwd, bal, [{} for _ in range(n)])
        if return_state:
            return (0, None)
        return 0
    fwd = [list(row) for row in adj_fwd] if return_state else adj_fwd
    out = [{} for _ in range(n)]
    drained = 0
    for u in range(n):
        su = sup[u]
        if not su:
            continue
        ou = out[u]
        for v in fwd[u]:
            dv = dem[v]
            if dv:
                d = su if su < dv else dv
                su -= d
                dem[v] = dv - d
                drained += d
                ou[v] = ou.get(v, 0) + d
                if not su:
                    break
        sup[u] = su
    if two_hop and drained < tot_sup:
        dem_adj = [None] * n
        for w in range(n):
            row = fwd[w]
            if row:
                for v in row:
                    if dem[v]:
                        dem_adj[w] = row
                        break
        for u in range(n):
            su = sup[u]
            if not su:
                continue
            ou = out[u]
            for w in fwd[u]:
                wrow = dem_adj[w]
                if wrow is None:
                    continue
                ow = out[w]
                for v in wrow:
                    dv = dem[v]
                    if dv:
                        d = su if su < dv else dv
                        su -= d
                        dem[v] = dv - d
                        drained += d
                        ou[w] = ou.get(w, 0) + d
                        ow[v] = ow.get(v, 0) + d
                        if not su:
                            break
                if not su:
                    break
            sup[u] = su
    rem = tot_sup - drained
    if rem == 0:
        if verify_flow:
            _s1_audit_flow(fwd, bal, out)
        if return_state:
            return (0, None)
        return 0
    back = [[] for _ in range(n)]
    for u, row in enumerate(fwd):
        for v in row:
            back[v].append(u)
    rev = [{} for _ in range(n)]
    for u, ou in enumerate(out):
        if ou:
            for v, amount in ou.items():
                rev[v][u] = amount
    state = [fwd, back, rev, out, sup, dem, rem, list(bal)]
    rem = _s1__run_isap_transport_core(state, scale_shift, rebfs_cadence)
    if rem == 0 and verify_flow:
        _s1_audit_flow(fwd, state[7], out)
    if return_state:
        return (rem, state)
    return rem

def _s1_residual_reachable_cut(state):
    """Return boolean list `in_s` of vertices reachable from active sources in residual graph."""
    if state is None or state[6] == 0:
        return []
    fwd, _back, rev, _out, sup, _dem, _rem, _bal = state
    n = len(sup)
    in_s = [False] * n
    q = [u for u in range(n) if sup[u]]
    for u in q:
        in_s[u] = True
    q_append = q.append
    for u in q:
        for v in fwd[u]:
            if not in_s[v]:
                in_s[v] = True
                q_append(v)
        ru = rev[u]
        if ru:
            for v in ru:
                if not in_s[v]:
                    in_s[v] = True
                    q_append(v)
    return in_s

def _s1_continue_transport_with_extra_edges(state, extra_adj_fwd, scale_shift=5, verify_flow=True, rebfs_cadence=6):
    """Append extra directed arcs onto live residual state and resume exact ISAP-Dinic."""
    if state is None or state[6] == 0:
        return 0
    fwd, back, _rev, out, _sup, _dem, _rem, bal = state
    added = 0
    for u, row in enumerate(extra_adj_fwd):
        if not row:
            continue
        fwd[u].extend(row)
        for v in row:
            back[v].append(u)
        added += len(row)
    if added == 0:
        return state[6]
    rem = _s1__run_isap_transport_core(state, scale_shift, rebfs_cadence)
    if rem == 0 and verify_flow:
        _s1_audit_flow(fwd, bal, out)
    return rem

def _s1__run_isap_transport_core(state, scale_shift, rebfs_cadence=6):
    """Local-bound Reverse-BFS + incremental ISAP gap-relabeling exact bigint flow solver."""
    fwd, back, rev, out, sup, dem, rem, _bal = state
    n = len(sup)
    sys.setrecursionlimit(max(sys.getrecursionlimit(), n + 2048))
    sources = [u for u in range(n) if sup[u]]
    sinks = [u for u in range(n) if dem[u]]
    if not sources or not sinks:
        state[6] = rem
        return rem
    max_s = max(sup)
    delta = max(1, max_s >> scale_shift) if scale_shift else 1
    loops = 0
    while rem:
        level = [n] * n
        queue = [u for u in sinks if dem[u] >= delta]
        for u in queue:
            level[u] = 0
        count = [0] * (n + 1)
        q_append = queue.append
        for v in queue:
            lv = level[v]
            count[lv] += 1
            k = lv + 1
            for u in back[v]:
                if level[u] == n:
                    level[u] = k
                    q_append(u)
            ov = out[v]
            if ov:
                for u, c in ov.items():
                    if c >= delta and level[u] == n:
                        level[u] = k
                        q_append(u)
        cur = [None] * n
        gbox = [n]

        def dfs(u, pushed, _fwd=fwd, _rev=rev, _out=out, _dem=dem, _lvl=level, _cnt=count, _cur=cur, _gbox=gbox, _n=n, _delta=delta):
            rank = _lvl[u]
            if not rank:
                du = _dem[u]
                take = pushed if pushed < du else du
                du -= take
                _dem[u] = du
                if du >= _delta:
                    return take
                total = take
            else:
                todo = _cur[u]
                if todo is None:
                    target = rank - 1
                    todo = [v for v in _fwd[u] if _lvl[v] == target]
                    ru = _rev[u]
                    if ru:
                        for v, c in ru.items():
                            if _lvl[v] == target and c >= _delta:
                                todo.append(v)
                    _cur[u] = todo
                total = 0
                ru = _rev[u]
                ou = _out[u]
                while todo and rank < _gbox[0]:
                    v = todo[-1]
                    if _lvl[v] < rank:
                        cap = ru.get(v) if ru else None
                        take = dfs(v, cap if cap and cap < pushed else pushed)
                        if take:
                            if cap:
                                if cap == take:
                                    del ru[v], _out[v][u]
                                else:
                                    rc = cap - take
                                    ru[v] = rc
                                    _out[v][u] = rc
                            else:
                                nv = ou.get(v, 0) + take
                                ou[v] = nv
                                _rev[v][u] = nv
                            total += take
                            pushed -= take
                            if not pushed:
                                if cap and cap - take < _delta:
                                    todo.pop()
                                return total
                    todo.pop()
            cr = _cnt[rank] - 1
            _cnt[rank] = cr
            gap = _gbox[0]
            if not cr and rank < gap:
                gap = rank
                _gbox[0] = gap
            low = (gap if gap < rank + 1 else rank + 1) if total else gap
            for v in _fwd[u]:
                lv = _lvl[v]
                if lv < low:
                    low = lv
            ru = _rev[u]
            if ru:
                for v, c in ru.items():
                    if c >= _delta:
                        lv = _lvl[v]
                        if lv < low:
                            low = lv
            nl = low + 1
            if nl > _n:
                nl = _n
            _lvl[u] = nl
            _cnt[nl] += 1
            _cur[u] = None
            return total
        active = [u for u in sources if sup[u] >= delta and level[u] < gbox[0]]
        startloops = loops
        while active and loops - startloops < rebfs_cadence:
            loops += 1
            gap = gbox[0]
            depth = min((level[u] for u in active))
            if depth >= gap:
                break
            for u in active:
                if level[u] == depth and depth < gbox[0]:
                    take = dfs(u, sup[u])
                    if take:
                        sup[u] -= take
                        rem -= take
            gap = gbox[0]
            active = [u for u in active if sup[u] >= delta and level[u] < gap]
        del dfs
        if active:
            continue
        if delta == 1:
            break
        delta = 1
    state[6] = rem
    return rem

def _s1_exact_transport_2tier(n, tier1_adj, tier2_builder, bal, scale_shift=5, two_hop=True, verify_flow=True, direct_full=True):
    """Drop-in exact arbitrary-precision ISAP-Dinic solver for 2-tier callers.

    When `direct_full=True` (default in v2), requests the full Tier-2 delta once via
    `tier2_builder(None)` (or 0-arg fallback), merges into the full poset graph directly,
    and solves in a single pass -- avoiding Tier-1 detour pollution and double edge builds
    for 3.2x-12.6x speedup on 4x5 stages!
    """
    if direct_full:
        try:
            full_extra = tier2_builder(None)
        except TypeError:
            full_extra = None
        if full_extra is not None:
            merged = []
            for u in range(n):
                row = list(tier1_adj[u])
                ex = full_extra[u]
                if ex:
                    row.extend(ex)
                merged.append(row)
            rem = _s1_exact_transport_scaled(n, merged, bal, scale_shift=scale_shift, two_hop=two_hop, return_state=False, verify_flow=verify_flow)
            return (rem, 2)
    rem, state = _s1_exact_transport_scaled(n, tier1_adj, bal, scale_shift=scale_shift, two_hop=two_hop, return_state=True, verify_flow=verify_flow)
    if rem == 0:
        return (0, 1)
    in_s = _s1_residual_reachable_cut(state)
    try:
        extra_adj = tier2_builder(in_s)
    except TypeError:
        extra_adj = tier2_builder()
    rem2 = _s1_continue_transport_with_extra_edges(state, extra_adj, scale_shift=scale_shift, verify_flow=verify_flow)
    if rem2 == 0:
        return (0, 2)
    try:
        full_extra = tier2_builder(None)
    except TypeError:
        return (rem2, 2)
    fwd = state[0]
    rem_adj = []
    for u in range(n):
        have = set(fwd[u])
        rem_adj.append([v for v in full_extra[u] if v not in have])
    rem3 = _s1_continue_transport_with_extra_edges(state, rem_adj, scale_shift=scale_shift, verify_flow=verify_flow)
    return (rem3, 3)

def _s1_fast_selftest_4x5():
    """Sub-millisecond built-in positive and negative unit tests for Catch C44 standalone --selftest."""
    big = (1 << 280) + 1234567890123456789
    if _s1_exact_transport_scaled(3, [[1], [2], []], [big, 0, -big], verify_flow=True) != 0:
        raise AssertionError('fast_selftest positive chain failed')
    if _s1_exact_transport_scaled(4, [[1, 2], [3], [1], []], [10, 5, -5, -10], two_hop=False, verify_flow=True) != 0:
        raise AssertionError('fast_selftest positive reroute failed')

    def t2_builder(in_s=None):
        if in_s is None:
            return [[], [2], []]
        return [[], [2] if in_s[1] and (not in_s[2]) else [], []]
    rem3, tier3 = _s1_exact_transport_2tier(3, [[1], [], []], t2_builder, [7, 0, -7], verify_flow=True)
    if rem3 != 0 or tier3 != 2:
        raise AssertionError('fast_selftest 2-tier direct merge failed')
    if _s1_exact_transport_scaled(3, [[1], [], []], [9, -4, -5], verify_flow=True) != 5:
        raise AssertionError('fast_selftest negative deficit mismatch')
    try:
        _s1_exact_transport_scaled(2, [[1], []], [3, -2], verify_flow=True)
    except ValueError:
        pass
    else:
        raise AssertionError('fast_selftest unbalanced stage accepted')
    try:
        _s1_audit_flow([[1], []], [1, -1], [{}, {0: 1}])
    except ValueError:
        pass
    else:
        raise AssertionError('fast_selftest illegal arc accepted')
    return True

def _s1_prove_stage(left, right, group):
    keys = sorted(left.keys() | right.keys())
    n = len(keys)
    a, b = (sum(left.values()), sum(right.values()))
    _s1_need(a > 0 and b > 0, 'empty marginal')
    common = math.gcd(a, b)
    a, b = (divmod(a, common)[0], divmod(b, common)[0])
    bal = [left.get(k, 0) * b - right.get(k, 0) * a for k in keys]
    images = [_s1_orbit(k, group) for k in keys]
    index = {v: u for u, row in enumerate(images) for v in row}
    tables = (_s1_geometry()[1], *_s1_planar_tables(), index)

    def checked(adj):
        for u, row in enumerate(adj):
            weak = keys[u]
            rank = weak.bit_count()
            for v in row:
                _s1_need(_s1_uint(v) and v < n and (rank < keys[v].bit_count()), 'invalid poset arc')
                for strong in images[v]:
                    if weak & strong == weak:
                        break
                else:
                    raise ValueError('non-dominating 105-bit arc')
    full_adj = [_s1_planar_moves_row(k, *tables, u) for u, k in enumerate(keys)]
    incoming = bytearray(n)
    for row in full_adj:
        for v in row:
            incoming[v] = 1
    for u, k in enumerate(keys):
        if not incoming[u] and k:
            for v, row in enumerate(images):
                if v != u and any((t & k == t for t in row)):
                    full_adj[v].append(u)
        if not full_adj[u] and k != (1 << 105) - 1:
            for v, row in enumerate(images):
                if v != u and any((t & k == k for t in row)):
                    full_adj[u].append(v)
                    incoming[v] = 1
    checked(full_adj)
    del index, tables, images
    rem = _s1_exact_transport_scaled(n, full_adj, bal, scale_shift=5, two_hop=True, verify_flow=True)
    del full_adj
    _s1_need(rem == 0, 'positive deficit ' + str(rem))

def _s1_interval_for(p, d):
    return ['0' + chr(47) + '1', str(p) + chr(47) + str(d)]

def _s1_prepare(p, d, q, recipe, vectors):
    side = _s1_build_side(p, d, q, recipe, vectors)
    placements = _s1_torus(side)
    count = int(recipe[0].split('_')[0][1:])
    _s1_need(len(placements) == count, 'wrong stage count')
    return (side, placements)

def _s1_verify(p, d, q, recipe, vectors):
    side, placements = _s1_prepare(p, d, q, recipe, vectors)
    _, _, offsets, graphs, laws, layouts, groups = side
    for i, (left, right, _) in enumerate(placements):
        group = groups[i]
        h0 = _s1_fold(_s1_histogram(graphs[i], offsets[i], left, laws, d - p, d, q), group)
        h1 = _s1_fold(_s1_histogram(graphs[i + 1], offsets[i], right, laws, p, d, q), group)
        _s1_prove_stage(h0, h1, group)
        print('stage', i + 1, group, 'deficit 0', file=sys.stderr, flush=True)
    return _s1_interval_for(p, d)
_s1_ALPHABET = bytes((c for c in range(32, 127) if c not in (34, 39, 47, 92)))

def _s1_decode91(data):
    _s1_need(data and len(data) % 16 == 0, 'bad base91 length')
    digits = {c: i for i, c in enumerate(_s1_ALPHABET)}
    out = bytearray()
    for i in range(0, len(data), 16):
        z = 0
        for c in data[i:i + 16]:
            _s1_need(c in digits, 'invalid base91 digit')
            z = z * 91 + digits[c]
        _s1_need(z.bit_length() <= 104, 'base91 overflow')
        out.extend(z.to_bytes(13, 'big'))
    return out

def _s1_unpack(q, recipe, data):
    _s1_need(_s1_uint(q) and q > 0 and isinstance(recipe, tuple) and (type(data) is bytes), 'invalid payload')
    size = q.bit_length() + 7 >> 3
    specs = _s1_schedule(*recipe)[0]
    expected = size * sum((len(_s1_orbit_table(*spec[2:])) for spec in specs))
    stream = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=1 << 25)
    raw = stream.decompress(_s1_decode91(data), max_length=expected + 1)
    _s1_need(stream.eof, 'truncated or oversized weight stream')
    pad = stream.unused_data
    _s1_need(len(pad) < 13 and (not any(pad)), 'noncanonical base91 padding')
    _s1_need(len(raw) == expected, 'wrong weight count')
    vectors = []
    pos = 0
    for spec in specs:
        vector = []
        for row in _s1_orbit_table(*spec[2:]):
            vector.append(int.from_bytes(raw[pos:pos + size], 'little'))
            pos += size
        vectors.append(vector)
    _s1_need(pos == len(raw), 'wrong weight count')
    return vectors

def _s1_fingerprint(p, d, q, recipe, data):
    return hashlib.sha256(repr((p, d, q, recipe, data)).encode('ascii')).hexdigest()
_s1_P = 191
_s1_D = 320
_s1_Q = 100000000
_s1_RECIPE = ('S12_chiral_ea_eb',)
_s1_DIGEST = 'ff1a465eca58907db7799a734a57e54e8866aa3c387775c61a3ef977c5be9333'
_s1_DATA = b'vU^%$pyZuNw%AcJ. $o(djn<nLgy_WytbMt>zPvGsA9`q5#quw}xlduf|vk>QLP!_,QOEYm(LK7HFMul.XJb ]1r7S<Q^OW>,_vqp$r_wmm4r}voseN:MN+o=cG3j6)7*9obh6Y0Q51bcbMBlWNSO{Xc^aJC|I?i2SVJ;5G8MB+;r=T0]gZ0-{<A!>hr6W1NLQP{|YFqDlVJ[eWlkM?Al8+h$R0I|E(KD+D1Zd3i4<p`~b@1!n$}g3TTk{X%=Fa~055WQiMBZ!SN}avqf=uMpz0Ub_fpH$*{Fr_ZP_=USEAs+Jxqu4-SqDZ-T=|)}S(PUL[?dNU2s]~*ek8,o$8gP9MZYD<$0h!TNtao$DSA@tCZJyVcDwEz9QxJqLn5YUM__E_8Es[e;>9tMl_&><nP<@<DK19ZwTE10%Z-[N`hJI;efF^PVXNNFOP^qjY58YSk7IsQi:7{o#+as(v(@E29D&SZz#[F b~ [+#anF|_#fd]-m.UT!*mxW+[B0ec}WP1H~etrG4oSUFC%s#IP*ftBGV7-OXEqJE#2V=Y sz~bO!Tl<-u!]|w[j+UaC,@VAyX+sp`Gb`Lq<sM#sA21-5N*#$87t_qW),^)OK|jfF>y-OlXuKN5@+3GCEc>&r?O}EOZu$iRpe7m}8,yrFs87[Ft2o(R?7s;5K+&N$^T9lg+p[)y]]Znpw%jcJXu!Jcm84,Y:V6v#5a3>goKQICg1@W2zxO51.n:(pG[t56CSB&J0Q2gz~_`J~*d_L] _~&N=|4iXf@ vCFfqVWa&jGA4[tlBXk4d7R5c{UL*M6Bz;pT[ie39I3bk_A+@9 r@Zi)w_N#gzhAAcN-B.llY eRTRQrxz#]?1f9E#(:*GB|idUa+AlJ+yEfUB&7+<%n!P.6G 4idNXn*:tV=og|)Acr:0IPFz)UYD1$D$;;PHu(th:Zu.}K.%d&p J2hx<>*@lp{)6Sy?*r:UL}.$V: .q^(CPXV$ m&aB]R^FaAAP]LxnY>OW4qhLiGNQQt{$$)coj+Zod3cDHGpa^g.-m#0PB`]{cH.VZCznUbt@?~ze@onlqCwYUc-%aQ@f_e$(tr~piOIejWkV^M*~+q<&zz%WZj]c_y#Tl#uD4>5XPT[f#y{S~m5#L<a4v D=._%XP Ni^x#L@D@Ex< 7^7]{-#[p%9atE7,n13NV0=[O>Oxfi3##Gv!l9WCzOl&2uxRNSwRcM6qNQ3oKj:0.eFOw`?{IQAXSSTNLQ5QQ-PknmL6=f,I)|~!~sGMP`YY^4pd,OGgp%kEniYYkjca8qNQ2v-k,W,Xm&s}kl7J#^T*{p%Atc5cJxS{yr_Sh;%a1pbP =Iqw&+ww#T)z5*t6KP}MHVsF9C29GWYwkqzL<=c^5j8w`XW(u1J)BB^W[F]K(QYefG>}=vcU2N<BV1x54<%NswPZXgfpn?1*1N005ZPta!!u-DIpR(WEnd*%-hF$}@qG3P1L)u7?^jfX]SfS{T~KrMfOX^VS+l8:r9kaL%,6?.,WXK5zYu>3fN-(53$z:jM)587f;01q :M)KT_*%8_V4o x%z3|z&}U3`HN@8gHQRW0_:vLi(lS{$-n;{m6D_*@=z;$ld8rJ@@.7+gb[4f Srf|RN`g!x{fGLp=wi48k]`q*3o<{cx$N[84vrFOsr[H~Xd^TA7wLJsAYyq;LC7.x3g ,&weR<7x+ueJDB7D;&g+hDtpN{^rU~i%oL[PE[:hhrjUv$rZ#O0%bwV<a$8)py{P`kskk{iI)p**|]K%VJcHE0(E_B(jMhES9G-Ig,fr|TuSPs fl=nr#nXB+U=ez=>I(-I_b(YMOs Immr1][pwBu=D11 @JVeUk;XT(0|TtYct5(6Qg1W_ i)(h%XEDWf<TOz4H09ORB+J.FeOt QT)KAJ(k.L*!XPIg4>kEe-gOb]$G$~)WPBAdoZwG]N_X#EgfKo;3XZuzsq_+NI76pgy)ARz4RM^xY)J~A[WBOm-B!`}Mv6s3Z-HX*P&>}Y+Z:m-0@mrF9r:p[GXNXen$_%q@VIv#F-|%[,dZyXV~~!n,R,zu6u.zJ*{O`34)CCr#;%f}4igJC9rd*heggImUzAb(GfD2pOLH-AUz84%P^TE;)_Uw+Ju7uUXf54m;,lk,cfaCw?W&u*:hgUwV%8[@fDT-RQgm#xJn-G7T|SO[Z!<W$5 %fUnAiI:ppO`xV^p!s3pNt).ak-hs00PC4lno>,bMPMHTHrfC!DD`-jJ&-IH^sMv.:1%-tUTr4sdORme+f?:{[ssj9#3M4Je{BMmlk>tB&R4slNTf.GfN7*]O5QsVn-=0=[?L?#%htZ)1]9R|&8f^?3#$R<7u7?(h9;heAIUCZ;,UqjYl{P(+#a`Xzi64xR5T-Aa3R1RBn ro,4Mxi1:hJ::a}qHr6zVytN 3a6,SCC Kh*,@ip7n_@1S1^S>)0[L^nO6>;L:t8rj~BPAwG`f#Ww,X?_7g7>_FV-i:FM<#?^.X48h(5.owY5M*-z,wQ(Ap_)NFu<O97b<;E4uGU30,(o,A0Os?=K{(3;0R<Qpm^x|,e+B@UvT]!TP.N@f~|H,BtPFUFZ^8i2c&Cl0el_f8m3*eI._Ky{0O3E)e?_Zx<I~-;Q]l8i#wc^]fK|q%<e+EM].gE@j_`lXGJxV<GN]b&]$Z!^guIJgtu;) *@T:]):Ag70(Oh12s<M)>h_DjLc]Fb{LYX}uUnOWTtxd3?T83BrWHeg+)n:6>KP;v7.BE03FJ-&2j!%2[B`U)kmL-BApS0Rz12w!I~AquiF5  J:kFE9gAeAiDmrsI1e+FVR&7=5ZX:FUCMKipH[m-7| m*@0cb}~om=C#?J?I_OtTgzu$;`v`#pFfw)Kvw)4QjG.4qm0fwdFA9ohc;8h6-!>@=,Hr]MWJpy#^k8b}9X)R4 Z=F3Th&0Afhu4]<npzC9o{2Q1@D~UqLMN >701,1=QM9s&PY`=.}BIwT yo)@6~}OZCJ(-Dpk&bw%-4>[~}P-H;_*257tn283w0b@rr4=`Tz6lm9`!InluE|w#05r#:wQPWp<RG0X W1[F9>yJ*Vhvj;bm..49p9@iW,<^MK~+}oGg4axy@~7nN<W-_a!67L3F*g{$|&o3:]*[HHv:m7}TKHax(hySfoE+h;YNKmKHduz!2!R7hs{E`Nk~iSq8nW0KS:,|k8!*]Ju+`JfQQ{f6?&k.2cQD;c*R] ?h[~eU=FYO;c9ZQ(EJfcRvx;=v<vN,R&iDO77)M3n?JbBsNn:Oe;7.|+9oVSh&xOJIq?-}2dOJ?%TjWM}$+0CojUyTfCXF|:G&aA,N?}W4miiWA*Yo,,HDOfJ? gU%W,Bb6@V0WD:E6Xq1m35@_ia8_<LbibF}KN`ubz|vjRv:fyjj=yiBD9SG=@2VX8r8D3Muv9U,$@gW[=~&bNS,C3aqxvqrZe;5]~wYYlK^yC;j$42$M4;hC@%ff% @TX,7Y+~=$s6q9fVuBkvGxrP%<Ms;S3s4q<z7>U[y]sX`<9v*3HE*Q<Y=Z!*f]}9.dB>VEBz%Kc7MJLLYe3bslVYW3KA0B-;]+p;2E7&gDS01V{l1t%zRAKv> neiKQJoF:#+)nOASLHI*F?Es&xL`?gI#oeBL`;2=bfE-:F2KcKoM?mWet!:G#:5_2BsOn139l^HCIeMHWqV6J%f|k.4=khr)[0ke?*v|hWVfh|*VFl]lNj`4Uek=P$i;4v8wi:UPLREzN|U| gBp7{m{$&i<jv_dB >J}_eT}iXCkS;.E dFP8=92nYww^W*h,0[p?okiE>kRiIN7VF:ro]]sW]Au`,;[kUKdsiEQ=XC,O0|XTT}4o=#pkm$3JA5Eg[4E7b>:8R3Msdsr,U,SBX?sa?X{Ti~+nJz.4G|Bbh^IZGh1?hYKk4R4sf[i#IvzEoQx-oq$OsQ]]F6|*P*tPD;g`<>{:7v[k$D_~D3,MxH_+O M:<W:~;Gi%)d?}t~I(a0$;VZ9s5F5j-U)c4*#NKhO4js FgH+h,^AKdZ}G{_I<?aDdt4qpjU)QQIa~X7uqx^>JY%l;2J{zj1^ML`|wl<*m xqrtd07}?kQAOE3h[zb@MIs|3}^LOx##a9i++$y97|f3#rm,,j=Dc*ztRVbC)gJ8XWT_~}-)oZ>pa!8^ &+bq;PMt[%*d@uF0f6A@^~X 0~)K[~dnnnRlen4nC!VOB~; $~^n]j,funfuqz:a2Cos|Hjkc4oH0] COsUm#$x?oh#w$fhU]p;0Pqj.f8gP*z_,(~Hy&E[Fa,1TkKm6<{ k!`#dPn#!dTR^rvL,_ov*oo+oAO$y#ZJTP=v%j;!7j~h*uavn5*#Dy5a8S~-HV6$LwSwCyU00xzO.O4vakkyp<hPx1Uf`}B}Zz`PvB6gz[wTf5~DFAh{PGs#7(d#dus~[J[[9,#%{y& +bpAa<!)8~<nz_Qn`9(H+,owfpAd$_ycQ6@.pA[_1|u,YvlHZ i2<GgKeYl^S jw.n]6!iy7u#lJId&O&!6687Me[b+nnSb{}!4.[_!gia#;inQ$KOU b?tgE|7<kvYOkf0`)8AxP{C]^L }(}2QuLn!L!f*Yvuc=Cc?N5G9Rk#v<cG69>b^Fy9#-A>v{9}za_jpVu8?3nZlAS)q{NBQWxKS,^V(2eelWQqC.j+:xhW:+Ea}9_`]}y:2HG:_JLZn|B{lZ56F^x%COk~o!nJLCTz4<@,3vi(.}~sP=[A!,+u-ntFhSWmOQ2_bPuj[dh}No~S<auW2h!&o.CkYH?fiGyS?++)Qt65e_C~4|U7FP]. cH)bUubX6m0?k&|f)>V>T$yHe|pQCtjv5%e-+3X(l6bd+r7H+~{h0.]ckY-BIl(M;ef+5kFPUWLRC489MWsXZ&Xn`:KTP_<ah$;?!f6hHQ{rm:)jW_6SfAm4Tc-|*?&Jmd#On!xN+Aq|_l1J6WyS+Bbt{|.4U,48SH(V{F(Pq{uG?#ekPrMj|htUz(KGX9aqvKW;K,i#+s-GI(vdU@VVxXQ^[=9L-jRmuZ*O%-URu1wY*PZqG`g*P%iM^uynl+~imU$FgaTO6eB$GLc-a;4-95&C*7~;t fN|Oi^8+?sxQY!JKlD$weVGo.RcOC}`pQ?pWy&IH@SGDQH$v_kjKWmfCd?We-S3zdQ_E{2pqP2L5WMpkb%&X2Nd$mkS@><cN*U&d3bezX#(MiO#QskDw<gz-N1O$z:h2qf%*h*QCV.m09.=:A>A|eI]!o$UT(UvxJ#rg*=m$g|-BS)-1]S6eLAWF>qc6rz`[{Kc*hi}.-SPanR2!$IZjjLC75?@fhIij=]a79B2:QGM_X-[?W@eck)N5EeRj@bR]~0N2^]w?-v;{_=)KtRVa&62iO`Kc8t5&xeIa_]mgQkYJVHhM5)F:E;bG^^3O7=w1_bu[C;73g*zpjl5[FtbJ|>i{:BFV<5jhWq#2ZU,nct)<j,,VT2H}K#H;z&:L`p$Ah[{H8(7$:EI d|;Nvd8B#5#(jabwD]?$[F<f_+l,%AMDx:mIn4Y`i3>LXVxEFk8kCPd,3oK<t{>]K6lms%2j=^{ZZ6kfiCeJWfP#Jaza4uc-P~2FpnVD]MPk89bsFg@ewE}=?>pF)[p=e@g68J!9-.hZkl4Q<&Na5O+Tg~:umGWV><owrDR6ftqT*i@U2!%2D%0JwdGkIf6 1ex*!)D(Vx{2+=1`,[Dqf=] tJ<OxI%YNv r}ohuC$5#fG}}67!w9e=`*Me0:c1,O;i15,;t~{{.;[E3JeDHv[$Z)WsXY?CU.{w`Yf[8lfL#MCM$+L7l80+VO5iToO9h-#0CcfsoU,kJ?I,#z-TSSscnG8j>PZhTaJ9xHs.:U%INbJRRc^!:Xv>meG[l*E9ha,@v@@vsW5nG&kMQ%I-Lq;uQRp2I>%q=.}P:^9tLP}!Sqfe:9sv3ZLXcr<Q9A&Umg7De6s_mKt%(q6=YCoVe49+Xg0Dk7()7HA$_ WVbC;CLfCj>Oj_j-8AsgkrxD6<&L9qLJp58a)$Far2^)BnkbP$>91v?K %yTr*PV5N}S]S[X}FXno33m)ns!C0&TrZkcGRSd*XI0~A9K2m*I= -YUtKLj{G-Lo@{H=b$U9Ota-2[,a3`=M7%quSzfDOXSy)Z4)_*A+rF8fqz]jD#s%,,rd>M.}@C%}H=49`s)A)xHrZIKqg]sP)UQZ?M!1jd*Lcy8U|k-8Jr#y+>t9vs7f=%>crn{`&cke]oBtf%vLUDJxtD,$v,as$4hk063?pI4j|0Si+5!e9$>ZeZYQNa,~Tw)Q<aPBBzJ1XJxp,#Ki#QhnoYlvZ!aYoR>!RdO}o;C%N`.-rICpAJtETjTx::G9w1GYEDN<c<*q1K$mF2I4HMODVt;r-HwM^(PPL)YskF|)cwUqVY`@3+CQ!%nfCP}j`Vj<^+xql`dZhVC.M9fFrpLeGyZM.e:RAXcUIAJ|[=n_KO0BetT;Jps<pyE!8S@YRf_a{^759z%Yi(sjBpp=)T4aj20;Kw*m.o95R%f5Ev_<8AF+ uC8_TlKz@Vi-3`y6b!1!L&^.%]A]`;W7~5%Hj*ob{06H}0jdF]7k{oPMjb7qtB}xnhPq=X3e2m|?cywO`d2Frh5C)No?M8l]t)Ofk9@sp7^KWS.ur7p-UfYdH%guSwZgS]ZvxPs lWXmX<Y%(IDMoqvWQ`,w[Fcd;,VG&b_S<0rN1#h5HLM(O,~0VBDLTk7LeI6<-YQhq~jq`zKF3L*W,[!<@G08?yjtO.HfidZM^:gnNk8d+9<TY7Tp+i>sudN8y_?-?:7KzxtA=!cI671=XVoFXHOZ~J}*%j?(X4S3(`1p|[Q%@kr[hK~}VG]L&NZge#>Cr|4T;*ZmC;~X2>YyNWjCn KAY+Ul&q`8q* 3KK;D5|f>!b-5HJn_]ULZHOGW .c|vz`):BtIKoqS=X7@^)vgFz*gX#xoR<F1(jp=B:;W]DeI%Afoc(]eL;xX<*FdP)[pRoLIOs|@|Fc0D_1L_y1`{he2v|oBEMWPT)zCE6l`P@x2TYU7|jUGMP%G u!5WZFULP5h`SZpS^7YYm~42ucPs:_-fdPME4@=,Yr^mrf_G^-.^(g@D8Bhk8:qF~[R6@9zgJ$DQWYvFd:w)O}P^d2ML1a*:]] KBD;;jTv] Jlf4bwl^T=JoV?|BD&*J6h1^6^&Eb1L(DaS`t$rD95.$Yq,jn7l);+Y>iyw,2ha}{s%O`-Gn(#ZWOx^]-o|dKpqeD{KCSOr,d.75BguWSD0?6%CnllaCX(&G >:v&5e-Mq,49)08I%+;s5PF<}w+vf8J0MiB=)C0p&Q::.r2>WJc72ftm=RXfaJw*rVXTUy|RW+i.=vbm# T#cx*p?pJKl^(9H|h) ])m(E}!,FvURil)ta8GU@4~sX@NtJ!sVR[eaXsTOhYirYpLu%Q&)AQ]CIETV5m[wNi08n|7oUZeGS ultZ,HP]hU04<q3H*}5g;,asNeVuU~0h..%mBz15`d#3<wFVZj(d?hQoQ#vr* E1n3.]5#Ubd_>]+73h+gYUsuW&uA35kaXgfUZM;AbStI(2+&kp5G;njlfISfGG&Gtgm*vN=g[o)>1b*09)_T nF )I.ULrvpVB_T*`MYedNE3l}+Dvf,=aAUMy!&#)j~pfL2cHHq9ZH7a`P]m3hkaf2@-S #n43j&n{eR:MBVxv!:w3HG6:X2K3G,2~(8q~KuQ^Bl#y+GkxP09;gG0tf`MtoUc-f=PZ).{YvZy<4g3>R73VqKOt%():wp[7W9]_eOVORP,W3T}l:Q+:rd?b!=G&9U%i@7YXT~n-}[jDKzFhXqUE5xs~{pgzJD]M#S,q?EiM!e3% *23&5RMWYz#C| Z?!1dKW,F*FgNkyU^wK<O|gJPQ]>BSMb9K=W.5ug{z*G&|nb6G:ArW,I,-w?x15u8b~kp#2NbS?&-qRD`@ZA;36r1aT#xP#;;^zQb?Q).&SHpSyItz&n$ D)UL=g^+K?lig?Y`HS~q.E=_e0ORr)-K%-I~iE`Z##XDDHCchk{JA~{];S1AACga(8Ss-`Q(_h=q9Bnc#3a(6gmfp(KUf;{fu+{7tv(l9z|`b%|mQcT@{2HM.FMkqiO1+Jn(eoI>4nRrwQ+yEG=(q#y>fTcLx~o%HR)+<&JuPHfLd$`CFrRD2x^x#SYA]{^y0OLHM#il2XyTwo%4h!HI`vt^9;.E3Sv|0 u7l0eLtrL:EQ.Mf;7~x%3lP$c1Qw{&F v0}VtxnmoI fefo>#rZ5t3QRIj}+8.OjeJjs>?ttIxnfPWUg1R~*jqfGUTVW3I<Ynyu0Y|Xd<}U,lVEMUw{UzJ3TPp>a}tp?C6k}h~Sy6`U7iNpjbW|%t(sda8W!icETN#XGZ=FY!7@&zJ}%G3WU,[t`mBBeUCK![BBcTv$IRQg:XU3u_HBfDEvpqu}bF#4@oD5OH4cOR$>4Lz8hWm]LZ@$`d%L64Ey_}*ej:v!z@#wgrW(^xK$Z$cI]QK3Wz.}>nsoT8-L4yZdDrboHuf^2J+Wp=@m)f=`U{aH~bH7&&X5)*hbY1K^p32^c{`JI$GHj&f^.*$l_g,X`~CmL)@dR,eME*Q`;-HTjd[#m]wS1o1IYpWz-lOK,wq~-|tk)dK0ek2PkT>N+#V$--UC_6Dw1gFF*XD~zZg$)`~oiPfii&_m1c^ZI$qEU=oW%Ub8tWXy>a)j[nwHp[c,CW5glDAxpav}PaD5s!C*7)Z[<<]`[+><g@k.qWO7Lb+mrPO0>y(_Jkc[7w~@NPbBt8dQH}s><Echdz2={@6|XsPI8GkPO:i.#_B=N1pD[r#?T;m0VdzGJ<d+n3U EnMgz$`2;0+&Mwc02Nf1a{b=!]tA-|2<<pcTO_ce!n0NU7QhNQk=5|S5Poy@(x,zj6_Kk#&Lk_>(-9Dsx1I~>5=S1Tyx;B#mO)_WK}_>EsI}q.*z|lS>h}RqkNey(P<yb.R~XNwFnsy<9:6OJF=W_unxXL_o}kIco!366B@U9D> st&9m%a8%r_$C?X_j#dV<);oVA5Fh.<XfL|=3Cz3#p.?U2M7L.vBvs}1>_Ko]U8~oTHRd(h-1.0w]GHQw?#P}}lt]%H#!zs3paVlmQg33pZYTpt_y(~Z54#aai-*AU0i27|B]NOLhkq2b+nH-<X8zQ^=bT7Q51PTcw:dA+*i9u<X!z^]V8 qDo1U9_~-i``bz1}=:nU$Cs92o?=lq`9$C(4CU%d}n|V[Ek1]C<cUS<cdXev^%-vOs*hC^$[GKrn6G4cm>Ri5l)a^Q{Y#r<Jkq$K:t-uxwGjGKw??VTL5 &rym`Re_Q:J!DU)Y.JO*^b0 RuomhHcO4Vlfv:>s}Av(J~|P8=|O;HkJGRS-nPN}z{8sZ3dOgsktC}QHtn^r|?MOQ^ygIMJzyP0M%)?_3sgGJVjU9M7FjA8_f$RnikKgHz#:G?Z%C=U l5p$cO<G<tq=l?Ebt#76tvnp`y}.W3)>Y)}`&5~%G`X^LH[0uF9rs&O)vM~=ivV+FK%4xNgAAp0%5_jb[0E 2No!BSNb5M5n[=8]>KKF[gU7(hFyA-9Q ^29Y1SzWZo3Yh Cv1:3^T[AtHY@$etj5L#)YOu$p;UvNy$|f>aAr%rzRF|=fQDYcWRPxG>F7uSY{$G+ztxYAR*x0S8Ol;@RA^D08PC>]FBf .UQ+$^Q4 0diPW_m>8w^bVixddlF7.kt2PxoSfdy]sca)n=:?Nq:{(Aq3E~ `PnC8jEQ z?rP4YTw)Pgwlic|yP^FO(wtyi_8*5BYdVi9c]]WHW=-,U?3o_,[jS<Nbdl5AnW];uxA`c;cYH6i~`ofW6-1U;J?DRl@Rqn? e]k4FyB8,xO5?r}kEjcq1l^ J&G;Bi%Qoh49f;+=qMGt%K}Kh`zty+]3Ig+vKb?-(&B.Na%hi[9|$(I>nH31o <ZZj**{<2{ENY51>H~v!9H0`)>C{U`Y^%,j-=hYN$cu1[F(t=S&vED!~pa1cs(>B)#^xib-?TkH}-%#_1$mFq`wm>Be~kHf`,.O:UzJlV9kBQkO.pNgh@lGjUA#yiWE}VF2pD uHoS-C=Oldkf -JVrJyy2D~C]t={J&57`%C1vjz-tVza_h%V7em[_8gAXl5YfdG_dl}_5XjBe{$+%!x$w=BAm-afOerpb {3WItOLA|l>D9[+QFQN?^RrITbyd=In}2N,v5i1M]PYE& oxFUwjSg?*PDooSp!}VC8#cBWD vP$b==R-r02(p7sCnt1>{d_2MR-u]k}%dAk:q4UI^!0.0Us[c_sca)yOecHxoW=t.F@JKDkz3+>9V*R],)6j3Kf+Y=gSy`QjE`T=T@:+m.<prKJ}3,~6aDC#E0xrvOj.k6U8)B!t-gC#FELaIr}%<5h-+L#6w55P6sL9-bi$blPxsXs3z{|5k*!j>lRp<p8U(3DPkcC^XOYW@PgzpbW0cU:L-TOg5+K,AJxC@=U& q,bII_QgfY0F=Bf?0VR?.KuULqBa>?Bia>Y=th:2QqQT9hPm*<W9;ZD+J#zbhiSm&2,RJkAR=)^D!&ceLe9V;rS;mW{XfnVGDmULN-Jgh&k[MqD>oPs(&x?zOD,4D5fK|80ceU[^h>Q8f0Q!`$K8!WF|-x:ZDxb.g0mrmVg<}fA*3~-x+gPR5bVS5Fbt(5;!MaX-`NReB5t^n #+VWRmC7f3R>X(x&tK>Kae`gc`ov(ee`}txH[%fLpIi++LXl=dZ-yCu<fJ>!NnBjhlWR`I.AVNFmDazGf&a[079@cKfB_w%xp!|S]IH#6`X&JSqD jF=AuI04TG;==l1kwEI2^-B`qx[*XW{y=ymd%Em,DBD#>&ltK7HoQ4HuAL?+]^Dm{[A|gwHe4_TfQ?o?yVLXpfF{v3 ?]FJWJHVyX6P)zuV0x)rH.S|+<RT>^oc8J;GE%1}^D%HI_:pZo(1b9nUc0[GMQV?#+`2m{yw)MO(SzYy^H5@2m0Lp|3BO{1-d0fbVvNMG)kbRAe_+A@5h%o09,Zbd}=c_p!mtW.@S1$YV<JqF[5+1QmwIzmZj6zE6J.XC~.UGf7#&VkO<_-$d13ev%Bead`NaB}yC)~;ex?3nA G;KiaQ-aP57DggrlYiU0:@b:wys+0r}xKL5l8T~u|uam^(dIupkU2rw7<{37gAibOAA;Mc9CWJ`%.6.kx$)2;@=(t(@kIzTmiq#.{^Ip=E`MDs*.<q^x~-U$i;<bM3D=$u_URH(b?stu1B;+=&sRb 2D4S1s_`%d;%lgD|r3qR}W<~pWM.uX7FM 0b@. W}*6=RsK$%Yn{wUV`_u,(YG[&evT<A9u`Fm]042uS&5dz)M:u8XMKOU9|5]2$UfB79)-#x.+h=w7bZSoy4#9S#p>0RHQCVj}R;qm?MgN0E|zeMWE8V6,VYM`]%10:Vt80P0Y a|=%I$$Av_*b5o],y7{6I;c|eM4Z0+6]q+>]e~HqqTf0tXOC;!zz.MTEaEujuV*ZPfvB4]vZRdOH!fXpxX&TS+BOTKp|9L5QO:?2cAY_G6eTQ=;(7?8,*mu.:kp6k,_u+&d<vaN&{ A.Kd<rbrO2K<dHwTUpB#gSZY n^p6bfDh+?}d;kKykhmH$;&jGQW{_tIk]h:a@%48iPDnbVXcs(a6}!rD%`#_GdMCSTBjK~S(U&$H7i9kO6hA=~t]Z]jZKvfb$gKKU40}emZNRi[H$aG[}X2viCObD%gsr|<svAYuDe9KU+B#s~7ocC*nUr2aAMc bOBmP}cno*}JwSi^B<,bCnA^Fqd>9Ae9`7Pw6#cKn2 5``PEu3QSua>W=_^QdYS@=gUy!I=BmoDH(Tppl maN?rI^45V|2?vBLt.>)q3?cjw{$?Fy~mK{MF%AoSQLLr2G<hxlcEz!NnM20(?:#:$m$g{>U2uG+4:8PCGS0;NR]Sj&)yX<_%#s<?!+PcmLzVYVK6_IenS)!_8_6)J3&TP`c<h}0u8L!ia};3ZvL<bRZJs*oXhT{gde!Qm)V(vklhhOUvAW^T#x$||{nSc?n5F 4XA:t]^!D=uJK@If!dE`<~_I>?zyxy1r^ohLLz`Wd.r]O6h%r=*@6, _VJz~XQmj>G) F.IdukB:G+@138)i?7?FTM5y@v}n|RX[L##~7>euT,IR)fs-C9BHOpD1&L&(M#5+.9q9 k9R%?o=xI^D~a%Q~3&`8PQ!C3d4p!D23Zfh0?Qg&HQO1a^n YA`(D`6!vlK(4[WWx) d,&[J1C2Jr|4P}!ulN3O=Mr:|@#au#2O W)_R!nZxdKb(`zv&dAZK+#Sg`ak:,~H@I#0EGbW8XYo[)@Tl@s3a`.`SDQQelW7Ab[}b2Y*K}].9_eKZn83@]$B@%%~}$;2r5Z+QVxaD`TVc+[G;%WqC@|}oRF)hXRcw7vZ|&7RM$bb>a]`),f{21JRpa-`W@P#bFdD@+g!Vq*}$7zoSEh@WX`qzc9*O+|O&soT^Ep3EZ0JFH^6Ru}5U5!>iztRhY@x^;1xM BL*.;_o&Awa^).hkmt{<wpZYw`C%_$[Q!FA [^H7&v`A0%xR7WJa8^*3+).zKj6OE&`wi&c=kl$@77;01SqMZ[kyx5XF4i.wE5b:_`SRFsolPo<_NFIMVt<))ZTl{>:Zur3UI~}k_EYW&C:$ef}qR>G)TJ<&[= mTrMj&Pd:ALDk02xb9yc7pYVWdX][g)!%r{.0Apr@.NnGcwjKOa0L.V`B.`C]vVM5@&m$?TI&*pl$UEXnX;+3kVsGdV=Auz}(7BAa[%5:_Z@Vqr#I%UN+cLK2GA,>6H&Bh<gh -KQ l(wvxe)dFW6ySL!Ol_Q}CRiECa$7bGb!Nq4PL9vkW>3w=^fn~ZKLp?Es*.=AfMICO(?C3rZXlbx:27rtvQ5aVS?cC@,p*t%r$Rd@pHbk:m<?Z!jVFFLr)w8 xhncT3y}0vmC?+>Bx(ouoKqte-2!Tpt}1]Z~CH{2@:|au6MTIfaBb)295eptkXn0PNUdcH QN-ZxB%@m~E.|H_&l|:hp.S[TRljwtO+:Da{wvBPtSeHH=_njYbvohZ78JV]3h~vUV$vHM!3$qhOBT>Uk:zNl.m?d4CC8atJD)mp1_fGolRciO#`C1pv6ba2?|ln4kjAO!&&KzqV+!AZU4i5yp5JI[&LsB{E_+<CC2[Vi,J5]G35kR)Pn;X@SJ5;N*<YtaH]jXx93ZsOgz_5O|U#!og`=A9$xOz>PMarU..~f.~0e&=9h::D]mVQFxi6>^h6][=~PDPP$*Pd~X62SbI@!H^es$OgTg*#C@jU8%#Juv3=$UKdsHQv!{-jTWj-%Q9-pTcivFb+ 8D@Y3 q^@SujZ~7>V].)+m}B=Ua+6ao_6M92YtFFv7@wQI&u%o],2z8y} #`aO(gvj(}w[,G!,R?C0<_XtSt+7h_=V>nGixLY!2?HH:%=(eD6&cB4G:9n%q~=w@S)b{Mfs1( lW=G?.bw?O<z{9ap6~F~F5lJNEH6[ay,Gd:$98EG*xBjrX6 K9(KIx#<ORgQ-^`v6)iO`G_Z>_VQ4Aq&vZ:z%6BP_<vyN&HWDLhcbzNXmmZ%tA0>76{r;fB3pMs;~`Hy(<nCbN_2bEnJirB6M^:a]b$LsLU?6PVpg8Vf)Odgl#A{`V&3Ki.Z<r*,?wW@bpTqBb*H}Y[S7b:&:(1-f6iX| ye7!g9&2,o^IB5v4W|jdlUg$vbJGcd#-asGcWH+Xw,HE.X4!X8_9~!*nRWl{m>MEJE%Wsj,bp3HCf2xkiRG24{_f})*hNazH-S^ow[RTH GPGSe|~~Jno=S,,  lpe]*Q[LEd:,6xr<`,RXC7]c;%F~*9)}{n:xD<x)Y{Cig#8z.2pUI<c9xuqlH?cfq E*-[,<+v2u99T+Z;y*7$I9 ]BuVu]RcA$1JB-FO~_-1r`rGw)y9Bya9F_Be]7hQv4{.GxxpA4`8YQbF#tD=G;Qs~^!@Y+)FVAXv8~;eXm?j*=gh_DpVs(V}rC1vfocmQj`0Jb[oP?XER}.RV@|Gk1elaNIgt!IE1-q~#v$1[X!NNZ8@JQ?D-](IqZQBke(%?Rfn.4|qHnbrSj]g$U^}CRR+=NBe6twZcZ&N(4T?qj{r^o$+wKA.;;PH-JS27gcdhymZ&6+{*2.D!4NMxd.^:Oz~G`PvfaO=GyO}7:Q 0JfI!GVbA<_0Ynoy)RVZNU~(5chtTWWKhP}6w7Y|}L<dtNi..`?&C}Xxtb*RALo!Mtug2H-j_vBn1~6)-q^ElTj0qx<H1cSfWlkgew3)j<Bq1Dm5 RK(Jr}=t3pgcA*XZ9H66AjSh{1a&KW=A3 6ynr6a}7q7:;#a|$PI_~,[1Y#%+#Pl,SLH_zS<Or8}EW%Gnl.:1;%aK99v%}#[#Y$~.1dTP_D:h%xL+|.ff?4dOaJDr`?.m!Ya})r|hT?qWTR~VV9Zz`g%m8b~I]kc(:qw#nR !<|Jq<`d@d)Wa&Eq]((=d;<jZ!.qRC7jc,|gDn!:CDC:uR~qV;$bf#ekE{7.evv0{x&T;PA]a<O%$e(%V`?X-Vo5RAV|Xhu5J1ff,.V=0KiTv~l*:!M&> 8L8>c8if9G17tRa^?F=6T`o6 Te5{hN-DdleYJ:4)Y~$k.UYkC?5iD-j_4{3=IDu Kt;I-~KHd+0L_n=NT|fgMl8LD0(~c.wbJC ?Ew6]vESow7fx3Lwa1%8AsO0]fh20*p|$;rBcN>wn$(JMn+vi.MWA`gDYuVQY@<HH-7jPOa5@.gqfrOS1.1iJ?KA!2 2amEXQ%D+`idpkTB gXY(W>q2Y=2$ImuYX,UqKzA)ayOw<ReJW-[DK(T}<q57)2mcn6N).^y*bC1{>)i-4n-^[@30q>K~lpssN]nK=ds[pxn;T<p.wFs]DjU~Qj{*W^+!5bPBb*irBk:xT5-e>XQ44h#U{b2![J.%c:sjNCP9;JJ-CEpf^*tKb*[(Y@!C]W[-HU5%f4h<j46OXZZ FzX5 mCML#xeMF>4VSPN&v%eZjg4iZG0$NVLpQP8;d)XGI2SG,$H98hiOcU%<_(kBk@Ic-zcT8l.<zEc74$C Bld]dz=j2eQR=[)?G2f_,xO9Vw<.[0E]7=W=GUEN wK!]L15B=:%$Iv*=P(R@[0YS+w@.8ofJTy2`C.@a4WAq:h^1x?%F8`.gbq8I#W>y!IOSeC0lG0taJ~n!SmmI3tZVYO,{=Y~<X7e6*z%!c~2aYcn*].OQ$^,+v.<z?CDf@Ozlc|0J+dcz +u=g=GEB`UcWY%x<(&p4v+dC>i0e>1Hqv,u z!-]aRvtoX$<=fSQ}LV74ZtjJ5*6*b[FI0IJ]<7iY9kG+79va6i&P3zk+YEU!7~z.E0f?!Pl`VlyXS)&fDuoZhn?B!N$?iS(u=v9HG&.NH]y=JDt:Lk2L3V>?%{x)B$2!~iJR>*ac y%3c`HYX|bjw*U(jcP+wG:Q`gIRKv$-Q*li8whU[;1cD6#e>c8!awf9_;H|Fn%Z3}Aa!*j&X&Rz?F4D-SG0Q-^]@C3vHty.hv4Jb)X5,5_Fp>8WM2iSw|rw3&*Moi2S}22Yc`e#T<1nhG(}5).R2&r f`t`hm%8x4mh59|lFnwdT%od {I-AC#mb{RMV|NTSpimE,!jEhd>.wkjDa].!Y)-@Rjc1bhG)R9{gg`on|x*OOQnM?_>s@oKB_aBovl!):9g~gFTTCh4a&}l^ZQ@R55N~1=?>|}=f%#2d_AO+NEVP27.~aq9}7k}X)$ph3jY{sa&Hxts&yMsbO{AjC#VMVS<WMq7dqAAFfFW%rlNK}6g2Q9kHf{*&km<(2Y=lnAg5d@=KHk*qQwfU3MVGI(p]<]n{u 2N^S]9W(IZjMU2,YyR-k<9Dl!`Mi*|@Y:pCM] @7y#?JqPYbC_qhoT_JR;z2B=(i8kRA;Ck%V$4PW{aQkXu ?yJ_5(qt6Z&B5v[HI$I_5xZKmfKU4^tyJ?j?5)WIL#l#HHjl7+o(u=XS5]%jiZi4S]eIe}StJKhi}I4B$;u0q:Hq|DvEg`saD%_F3D63JJf8q7:wOEP1No,y?uV,9c?]9Gi+qE{8I=bB<pR.m=:l2A?iaW*4QsUIJ]yk2TN=yd60mCfEo-y~a^{o?Gc#VaaXlw=T>EgvqJN<?P^CXa([mf;%7tF3CZVX+97N*.x8|xyW$?a&Pr#wD7h9m[hE{)Y5xc~#{LT!,mtrZEvHolQ4.LK;mla9 S%KTa)[WTfTE>.g7Z2TrM{EjR{~l=1Rmv-*:6W<?G5%z%ryrL5L3@Rsc9d6#yf]2PK=wnYgi1jl[Wi4}HfWH=$`cMP]|khAoi{L6pE%p27^([:~^P!?0m%Sax!(0 `({B1OEfPNs&G8S4}35)}4IcL89]dA2z52Xn0JDYy6lM(&G{gz7s={`f]vWTy+PXD4K8#lG1)L:*e4;eo;kQ3}_L>ojVJ|Qy;+m`dSPw`a#`um}a?X^w=mk 254j^=_mFM- @qBUgSm@%LDztyPiY2*Hc#(^4$Je>i1eNY7bq.nEZ0Wc|7icymPS,{<C?ZP^X`MtL`{I8PGEPJ(7d%%G`q2gh45Ef45^:~UHJ{D17*9UAFlI?0?v3e`]fqn5JceM4<K>3Fo^7<4?ub?ibW@oM~Ta,nesLy+nD2}mQ!Z.i<.l~IFW!2GWSb*GK{1!*xzt>eABm3wxr~8u8<ya{dFo;z<@P=+`Q3~92ix(xJ9(j^<(<xDfEOx)fIOfk*{&Vqw@^L8p| nmdBM$bGfO$6Ze5X|D3-dS|5._sb]e`abUTiXC-8.xQ*+[JWt5DpRbbq|O4.>1NTUtyk,^#i3O:X*)IXG+RDgs ?BsNLAU]aVV<R;^T&4E^9#ely-IDE`-#Q0F#%l!jQZ:jAf>}sm8PwZ9YjTqBbM<co$Ts%*@eS(a]qz20M;7E,-D=:2%zgc+nWhJ#o$pR]rtV@noSaKwxa%s,#4WJ;8Cc0&>3C|0 p-!BgOhRBkPLJ-=U)vZ9?,I FJ=#lkN(~nv<5gb_pW.qFRJ W|u9-)vbA2r8Q(-qhKH2N40?{k:%r?tT~U+jOVyj<cj6*3U:nCjAmh1R1I91kf0?~:.Ito:4}C*8)XkGYJ<]r3qX%O%cqBa9g8F_~0#rmnN!p,VJhv# I,-`f#$Zy+u8W:9y,m1xSqI`E{4x_q@RY3=)frQBDpED4l%~00s,*2l345r*E~!$LU2m%|OCkDbSumhG3Rx~} Ix*=D76N>Pf9e$6rjN!t0DKhyJL1%A4TxhL=E~E]:ZC*+s9zH|k+9Qp:zjms:YUN$dl|47L=;TG`rvqJqFp(uGZymt3<Hs%1yDS&7&G9Ey>j&W_Y_~kY]l:W_^LyVr{gns8F=<v8%;rk,W.Xy=wHKTPn`*r]x0tiI{Str1 = c,g:n*e&ioQOK*[5!%JptQor_)p!jGV>E_P8C$Y)X]+pcah1LQ.6B{EQg^C5VO?kffaka@PVG:8CaMyi$41K8^LJ2I!seE}A0;Y9s%e]1J4LmzM|e%VDlzFi|jSBN8%}q ]L1$R*r^Zowdfz9*$>NFY3)Oj!A,{T=LniU2[hO fQVfuMEcCLhom7PR81@M+SLI,-Qx}@#au[O.u_Sk|NT#XOHzWNOI7AN}H0fwm6#`cu1`yj`}VdC?kq@UPq,s+E3a.i=r2dCiIPR2F3iSAI<$)h`}_b Gw)xG+>|O;W6G{$q1?Oy8R[Yu[tH;gQo$g]-*kiD Aw)sk%89cjyiwVmvSv+?oi12ECKasQDjE_7L(QA|9p+D?vx!]n_]@!:GrYd[B,U1kEq,T`YU;?:+wRLSuA-*]JQ|ElHVGZf#y`^n45%&e8c#owfFCkpJU3Sw&hu,:rZr4iLXI!;cxHEd)kfWu[GkbgEv^;.D<):80f*XefWuPR)[ (7b6]&!<WsTzdYwxuM*!gO ,${>T~6yA<5m5X=>vmvc8P]+Ny*T*Sn=`ShM)7lS17G+PFGEU$dTO6UKqk):Ui+V@)q7j_G4*=d4LQlIN$!C<!UVM$Df)@N:=73c>O9`*Z)-MF=~^V*JH-Gge|Ywv`w]0+ B<vuW(Bkh(J>IN3lS[r?_l{Ww+HRsE&J&mf6v91_Xi^~8:APVp4?tRI QTSJ%hJ~)PiL*K!N5=}5MWF:=7H 7T^;`Hz++6p]2c#UUc|D4d[$ ?R8I=UvWms*F}<gk2PJFy&UEODv.`o4;h8(`)h5wIU~n8sVrj67ZGQIG-ZQ;URLr|;4bxs{t^v1io HqM+G^ F@U)ik7H#>$NA~L1]F:x7nrAf7a|IThn1p3A)nd{?VI1hOc;;J&G|RBxq8N~i[s}b:99=N=iJ`bRcn9j;&N-@Hs.KMf*pDP_UE|~FUXS?W_GgpinUYI-Tam82SSqV_Sw!7&m_T5!zfq.n^ $^@J]9>%b6E{.j3N[<B:UDy 8Q{EyJLr>VE^3!QG[}Z{am{l?ctZG}YH BRE=LmtQDKB@j44Clb>ts2G,bUq7z&$V&VO*SL?eE^A-$NxZ}2#0pA>YAZ[[5X w+z:%C;kbebhxDyRcX[;h?<0=`j82M<*!jj)d5g6aR8A_I5h*yl$Y4 0@qCCP2gAoDxRkLt{zY#J~8K3Exg8Z&x|mT|e`!D*|O$X<KzSiy-^<&nurUu}hAS$=U)l=3>;mF4qw?QgiiQo]0`@yH 4%38!Nam@x[u;jED{Zc&,Sq$Z_y^Y)fTI)p!ZyczCjz765R1b&XNT P.!n$;eZ <=Bp)IDbEnT]_OsQyl~l,H;gf:K9,UIL|gdoN|P+zm0,G{F_zfF4RKE4L2gBj~#Zv]%^.V[PfaShpc bq{UtNh,V$a(^{.4KF+m t]_2fs23VR~W!Z,:4l=9g..s~^Am&b|L~tj8n ;WrZx?IuzO@AfIEgj_mONv4$U!Z`RH(}Ce,w;?!UKklFF7HCSQiflE@=*Ii?@E!R+;M6|.t!CH;`bXwS4d6_({EfBt{,=OeIW[;]z!z{8+zR4v!{+l<;[+ 77!2l%xv^NtEWJP*#ms1=:4s>W8(g}JW)UK8^Ek^KDagSmam#F):O9H^)9f4K^J9J<(]`.$m-8s8=Ey;MKAuN;X<rQYzDNG?|X&f)1.+{t*KJC$^K@^OfOii^AWvjUJ}I[S,r<%si1i;W~o3w$1dWkg6Y!Q$;`d2;QPYGFPFA7-WzLC`9Lt@r`b2+-[Sulb6V=*J$-?<F}5.z1Ecb#7f&Wo#R7(Hpf h)Q5Q}vgdH`#s_L2+rY?uO=hySIkzr.^C_a?u~Dy!9t)iuP5[59FkirvKk9!KIXp54i^IIjdOXP2ievji&2:u1NeJu {v@X>%}Rb;,S{.:4 H00W%Z0uX!=PR~Rx0bmWi27g279KPK%&YQ-;,i+@[0%V!rg&W5;d>~t`lAL%N0BT, gn4j]gaDT9FE$w;x`wnrdnW]SjtN$~=;E^}D#X@t~>,92F.<IHLd< <4B7,AvvK+%0X 9jtJ;+sl?YuY7|PTN:z>i##msG&vjw ARc(@j<yo[w89>7kjnE3j&@4BaakK7#gWn77XyNHq%+5R%kv3:=)+TJ46msp1V~Kr_LJxQ]r =;ku8}(Zeny6germE~m12Xv6,V^`Lm6A}%cY@mdk9a#M*.:B%~86~`wYyw@8D-_ZWSG;+){0:86eZ6J5,>k2g[)C_rvP{F_fXzL}1iOT4j. 1Wk-8A]PI0w88-WaTr7zV^yr!6:: ?^jc3UZeoc*d90-DXlL,vc||=&Tvfmpk.xIW+MXM0v 0r@C6ERZJF(z?fn:}A25NMbW;:j{4xMV~VR(aT7>vxnJ&g $YQN%?b0olz?lcCgkL7_!@UZTUq.kdI^+z)Ok$=(zgA2gNBCGq46}N?@Z^|QI~7#Ol*A ;lsZ2r)R2qufpobV(u>K{jo;9pHjHI@n`de.F pjn4}|?cjpHRa=gmUtPN8c#UG^aH<$%D]Y-Vb1Q4^Fl?f=Sq2erSN2.0SC0^Y8ndm@5;p(5:ASCr:sO.g4K&BA5}C+Z.-<yzX{<*|UPfBU+<jG}T {sSK}gA 8UjReBqY>`2=zsSa, ;qAZ#j 5Ya{;0<)`npy_m}xW`U=GD<`qo!9kz!]_-S!gEV}N<1}QBOUl9F5pIe=$uZ=2<d*[d-hQN(qk*XG2d)L(?`1E$qUz<OHBWY>jc15x0|x&Mxo<v@DIX:K_*Nz2J`SiMy03mfk3C=={Jyuv`];Z_3uXv+`RoTF`qk=bf>E=PI75$8THKf*I=;c=vf2;up76IgA;gJFph|k?:QI1H[]igvLbs^F7:Dc3ffeVq+NMp;!A%[>iTcqowyV}Nkjy@BZ@I>Yudx_q}K6%!h6 x?CsD8G0n}s>T3}]t=hDV~[ H`51Eg0|:?$Ex.]^Fm67YZ&:7;)hZOZj)Q$}eoh^e qL1T((vid|Wci}8mf~RUVyuTNe$I=:?%ar$O`^=]<9_m.nn(q))4Y9GDbLPMUp%!X.%^Y^}t1QlM%J){)5;xJ471TX!z20{N])P`ZAtXL?GLKw|NxtXA<<bT<P6=QU<!RBlRpEG,IP:.[5Ga8l;kv._24PRn@IwYFh,NmUOs!+#6xtX)YSi$y$?K]7uz>`*X@&)d>uw~ncYb$$bepVG8=Lhmooi @[p9vd,Zc3*0A&_a g[w5.Fqh7.risl7fTAE+rYNC+U:Nc:#mrRo~W]1fu([b[=Qtw+pH@g~J*d*&=_jalL9|R &Oed~SO!.M_K FXIZg!vs%JI)LOhJX_IpZTGifC(j6Wez<[o=0sU`V=sd}i8&N~ROze$Er-#0.?Rw4]7Y]z>x^B#:[bww^9Z9cOba5$8<-Zgr_8L}@Z+P%q-dgk@3X[$jPB6j&M1}~HJeV }Jmd+e5XR`+c_Khhn-U;DT&<^EvB]@%|P1>>2M,JlO*Y=A?!JC:Nh)***8SCh`.r(z!dt]rGKdgtUU7;`rTc TP{iim=hmxwxTL{V>Dq7]LcnL12Em-k*Qc&!xV?x2KiB}[8:mFs>dHCewqL5BHq<TAh[]0S7?l?JB<;^?gff<),cP1=e@cL#C{ypF4SzNGh};(N88}xw+YUAU<4haRt{o.VFrwOJf$4039G= @44N]bGziYe9s#3k8,_er|_7]|Ux2sT3B@g^jX^b, ZAguSiRs?d28#-;_Hw: RfaI+S]k_x;&p[5Qh=bo,{H1F1Y[`PK8J] `(d7Va~433_z`szG[YazI*<MLbj|c%3&}MQdkZlZ$%Ul;1[(Q-t <Sx ZULB!aFH_u~RM69KMl~<RYA2S%^S2iJK1tHDt,;xnm1guaBKz8?|c?5;<hYcFG`xq6<pFB7m[`M?YE6.k$$u$J{TB^@ |!@H?1?M2RMXO51J{8F,V5jpT-6GKZ{)J&(A@XB%e$268&`#Vx&#+{Icg 0*p+<SGT)9zMwGK3=gDdXiwS5RCGu=JOCiGo0Gm8)Y!hhqa~@{wS otRWx;sDTR2Yr?dtnrKH,Iy2jjc0mZ3Sy0cM6tf.hb}*9AUiJnaiB))#H=<BlUKKApH89a]LgQshHQ*a$Ra.}43HK,7g-;Z3Z?kg-hiF@9YU2fORC?vp<TpJtcFs&3[r)t8yYFp@_mFk+Lf$AX8]Av}BvV7lz<B,n6c4,3}vi`hCv=6f%UXO_EYv%1%Lx_(.8,wy3@qJw0vkNL;4=W(>F^oqXPYuKYVUq}Hd[(_26zD_<^=<Ay,H.IHC.bNAd;Jrz>(VE@7_jBE^I@O@vL?E)IoTPRAxH$Q{<l}a%`zFonj@OQci7?)6)Z250XP]w.Vhu)W#Qq..WVqMLg;Hz$ek:UCJA>eKz&$tv=Do3?Ga&m_#cFRKxJ6NVuku:dT*~sq*kx80t3$tf!9[{![^fHnsn#)xA]Op1:r:cM=*5!xre)fWh#!f_!`5_i;OCS[6 7>V%`#%23%!L|f.d-$KcHTgbUK&(xmDJ8&j*V{l-L,H-Oo9iUUvN&ZFmX14Kr#J]w@-1$Yf^Q|tBHlhs~,XP0K aPSF{KEY2j :_3e68]2Egq_0@rL}S#jX3xob}yTWxSj;YFWsfU8}a}qO<k5GJ3Rrkta!4?irE8=!<j$MTezTfZmYV=QVOTR%kef|we~^-Ccfp}aI|*oBQ` <|4Edr1L%vTkzV3$%$>Sxf66M$uz)n; m|Wsk&76$qTl;MR?l48#AAr@%$4d3_F_5nk]#ilKLjkO56d=4z,gS8u6DMnEQ2q3%X>-#T$jf=CU%k}G@wUZxsBHyO)MX9Vmbpmgq>,9OjuBH{pw^[vj.:t+q$-)&RD+#{s5s[=i8JV_9HZQ%X8!Js.6,>[83-EM:M,+_d@fH5)tN,2KtZ1awb:uTI!,3t$#sa@55g>zgxY9=_N5;vl!y:T6}cH$@X} UhZN+HOUr^d:@Dwc*1_g9a3oc$*C9ZKOCNkG@_}Yxlf;QOds48(KPKqtxm&q6.FY_j)b -WSa GIoOG+0+?^xE<FEWg(f5QX5(w_)g)S-2gBv{DN9H$M0~.ghN*m(!{uXmCh,92T:n1njacOX=.`zw)(I.v?gFnkXv^nnLuH8fi}q)l})EuBFLDBh-eLhqoP|r9DyQ.v~DB])m,Hw!?VVI`u8(yg>Iv`OK &cN?mRXVD{@Zw:,~kKd*(2lOMLm<&@)} 1ux@z0DK,IL,d|oXHdbt,_RTm;fWDVLNZKD=ws8a>x}8XMvUL_S8Kp@k_mD86v5RM@}&R>3^=Q`CJLiH.._st#k_$a%LMc6I:;NAe{.>M&h@W*7hetEzp;}Ftc1u&[R6 24S]yuS*x-1KMP3[q.~l[RyMI7u[YBQr_2z+`JiQIFFET*o>T:MxO^,PO]wEK@vFz[NR9G1Q:Im(6gDVq.-facm2M~@pN{f~fLbV?^hxjT~SHje6icGS@A1crQIfsmCTb+j(c5jM{su.h81.9J<e7P:c(?ZF?>38*]GNoGyXo03,WdT6p>gRNb`Qj1jFlNvNj&tpC#0iS|G!d11:zPGqDkH)[|J+zv8?iNsjOva0TwSF<;4ax=.]&(;%a,j#|V&oT8JhLaWlF0[`(Ppmn*i5t9N8WN3oNa#h~RgSO<of.z!-aaNAz,Dy:Piv6056sxZF]x &7W~l{4&#s R7`iySg<150Y|Y]u1^H7hIS^r3}YHjAXcB%zuo?o%qW)PUV*oL2+Z^a&n1NW@[Nz73qJr4WK{b%|3(NBS@*PIri^8|N21o3c>w+0Q8GBj9#;mh.s6qbgg=XVE%.Hl:$35ARUS[nZc$&FP=p,Q[?VRS0([9OpqZQa1h+?Nm[9d@ `eq4@5:*YLdmB{V3Zy~;n5x;Gp#Q^|9&X,:;z&ERL|z[U irV0rYAsB+<QqH[DCgG8e^MboH_0]et`EO*9K%c1hi&]o.Gsv]VdaXX^l(Hj?g::3ZAIf,7.<X _!Mpj+6kT,WW %vb`g{0$`L^Hhub5y2a+L)HEtcN?38i^1u<fhP|{:ahPMWY!MF8MuF2mXP2+_N_.|e3o,A~%ft.6m1Pr1Dn[N1$kYT}Z(`@M)vs4j~Ag(|U.bi*jbNKE@9zyOp^L8*{6(dv^ ZG{npA,o]3k3{s2p5&.vJrO=e=s,SAuxz8`GDLVO7Nkeu$!8%fYY  >kgwdX,:YK!p-M5)S3|e+ErkC1sGLgLv+xkV2j?07T3FrOUKs8t65iCmQRn6~Dp3d{Y`U{mfv4-=x!S@D##|c1p[DqHq:lq6j2Mj ]%0YqwPA{+g8.<hj6DGw!rEC#fcB>Ff7M{cRU?d{&=A9?c*shy!>d@(n(bF&m)6,a!jldon2~odif8EBRcp@Qq@ `f:mFScU9R7Xm<y3gk-wIi9vWCVNacPzvkBWsUL+!KjvCvKZ](<+).Y)W8lM;tPw=v|D|)a$ia@{=<$r;j~l_1Xod)6F~OI|Yz3+~MYd20v(0#9!bf* H3;ewPf!YX7eKo5e]JY)B}Ft49J~*dhlwTyv6h%:-L8c!D0[VK2Tw=3D&MH%@)]_I1)8bzgM(ELpq6zi[aQ^2:N8`S3S=*+^gG.uehOf4a~+~ZEnm^v3V546U*{@3,w(WpQqVxXWu|p0SqFt.T( K@.$^*WS7e)Z)%Dk^}PW,RR2Y)pMvfH@^fpfX;}x&I44wWr`h*a}RF S2}S;={L>&%h{OFUQYzqEeCA=ub{JlD%ZG#ylFC7Mm7<>CLlywGU^[`9cAslO:|x8F^7yR_F.1g2}dG8[Mz&9&MFk.fYw<eccUl*>P]0ai8%JVOPFp6$e<-A g+aQY1^IyM0;@qg&rJI:$y!]h`SD&=BJTW0TuNy-e 3$k&%]~^k5lBt(`E_(dc8DQ_[p= kk-&=oh=pDl;lzYhRmA+a&N66;PCkh2W@C] g6&5J%e4.a-5)5pH~d)AHr]K)p7<z retHO`t6XusR IEmXX{4YQVT9m`p}FHO5|4VA07V{qlXuSWW[JHWlWS.(]>qY]RxqfuN{;WG 6;9OZ=pmcJ9)_H[~qW}-YZrA6f@%,{j,oqL )E>{k;bOPWWtzv&ABHZf[RE1wqnr@voqAr_]rgG7i0tK4.!?y@xdSRI4g%qQX7&]-orcf[>o U2<748&z8 AKd@wL)C,z^Y$35mwg]<_tHayU5;96hT f|@d~fn>5?;1`|Dp|BG3`&^N+GRWeS43`Xbue%Ei.~`qWt5I]Sw<t4iOSh;brrZ<d1Ju!bstU51M~_XCpX#OuU*w,IdDx<@x[8`m:K:f_^m CpjG[%lgsZUsR[A-K6G|yvyD] s4G;0I}_^HRO;;RdT;Y*{HI]&w.pVYBk<UaFdY6_0CIL=D$WDK#>D!avk q18&J9;n>Vq.CSy-bi+(zz:x|J lb}bnZosU~sSMmD1l-W[.+QC(@1to7u1e*5}Ta.>c(ct#C=6f,+s<`oCOpHQ)uT)wkWw4E0_haoO=xG%z>YPWeO#cS(<]SHrxL}o,=SBZ.J. :TBB[u1rJB? R`qOECsYqP$O=shCmc$BVLk%nVr<w[#?9bTtNH7EY3yteU]0oydq;|:Qca{fC|}UbQ6QoVP8:D.S0!3N~S,{u%]ICXgvr_56T99^?$@A9(3m!t>eEtq!67VJ!6s`Nml8%<Nlw>~-0yJW7^(|L)6}wZ#n>D<tswl49w9or0{q{tm1Z2Qj8$I8vO?Q%2AgY:JSM9>Ms6W_k3_clV*n;;7.=_*KM7Kk6FCP={S!RQ,8%rT@Du8&ft,H;M{PZ(7aW)Wr1#LZD$hbVc}>.aF x!gztF{W3,AXBqnW0HW]n#VW~&|kfc#L4NTD(s!Bpnq_Rx=Z@,Pr}+}z-K27Lz9#dW$N]`G4Q*,A]|yW+,v!rffGlftkJ?iwUt$O=Bi:=Lt utQz^CB4Q):0LZTS|~ RJmCbD374xcMegmo*0A!!ML:B@J??[N-rtd%T2N57hIs}:%jm^w_G(=LpEGbj!xdZBmd[)D#*S@lM$xSCw.+&rbHzvm]QRjjRv#iF7cd&Hte|^1^Xq|D2K)9sSm[_o-`B| b(m+4kp0lzV)Fw%(X)eMUrF(8!1pij,<!UlaQEn|~2u0VXL<2bk+.8$|XOVKCF<??-ki]Doubzir_-?AK9HGr+,&OG=&!aK*Al0M@ah#*K2#321RDInyBT>xpX.0a.K93]NCLoPu8F1?K71Dk<D$P~F9(|7R>$qBlO*79t,H<(Y.jmTE[q@Js. Dd 7}!vgGX5F(sOEQtcdnoFULN5@):O76<4q+y:Wd-%822sF+4JbH+C1V-lARmYBGWi@]V6nSd`eqe^5hi^*g&dyDef7)eg:i|X&k[U.D,jjvB[u8}2AdF*roJvZB&NvAp{n];f>4uu-cKPUqiG#t7IOc=5IjdqQ+{LQ5@A]a#2Owedq8w.8Wyj[slHrvV*gUgm99v-u-id`;ywwp9N EBpc3P>f:U>iu0j#!v47MaU:o>6lQb<(#{%Wi!]qR]{[Kc-xoJ1YaU%(ped7@2|]7UVlN8g)xSuLgW;-q>Ag;>yzUT)NN9OQ3p]dZ]`KRX%Jx`;X0nn7wei`:A)N#?I5Y9M3#4VZ~gyNQy3,d?&&:QancX.P-LV~k^G9lvljmpFk:UdJf|1pIF%uUq,7y(1-PP(;TLsc%Pd(|E]0sU&:uZXpw_S4Nk$:Att0d:@0eopjWnqKL#n(CRzTnT4(OY5Egfii^]@:eTqzHf<[z@easuT4SB% ]Hfjl9!|ldYoU=-$5(.D-G}xx)%M[|,)IFSftRs@gqGmm6j.IN8GA@@%;?^U)snf-?i:5_vK!M}|kdd-*0?IGJjV?E(WR=a!ha]oE,6Mln2xiUawcjoMPi<+[5ya8~1G*#TkstSMgjV(:](||BdnA>gH^P~}0hUr~KbuG=p,zMLJ#P_y)6tplI.HLdwG]$V=RnLWx_I``=R7IdvS-aN,jrvgiKm1T@ZBi)ZsO_Ld94wbGxx?kZfS0F9AYp=E&nIU5 vo@MdK.FvgBa{-lx0`K}4E:*f~TyW1e0;fKppV>0O8Jd!I,Vm={YSUGIxKZB~!k9<b?12]USPpaVAn_^>[j q} +80eI1%+`46_5M?WcGX%04.kxoF}G -5BDxZUA~;[>i6-33~$Hb Az8q*>1Tf`&L4Y(F0%OGQiumgIIi*xZKuiOLUL^:eneUj]ZT)*1@]&E<gm#;Ll].@-C;2L9yGVDaG 1mZ).HAYx=bF0&Km^,XMyg![qn(l#973b6l^;kT}V>A?X):y $=|>%0=csUQ=!#b$r|PG]{7o4g%z=IDi#Wsu>]FvZXA(XT-yh`&Z>WmQM(J{sa(WAM9*3<R=RRr?5P,f-UlhoU._!d`)vclRY_2*Y12u<=^+@&yR)&aa6D:-3hQ@6uQEE,Z]mlNa$_9!X0aw:#&k4f(yLI`jTSjdJ`;Mo`BT5}ID==x$%q%.lVuUt*!YqODx0@ss*5Z]Ys*Jx CX-w)%RGGSE>1(WK7MlNao5&1RcaCu?fl= ZiBS9Rm>$WX<r-9^25LEQUJOdk&+VK`saF~5!{Fx9(88]`;eVLPCSIYieu<x8c&x-J3cE V`NV~ S:?[)Xh^.5P0tyFHr}^m6j^yrgqTy2r>B 8S2A2oQ1BMn9(#Tu>Rb3sK]P E(>J!RcZ|Ny2@C1cEHH 5r*jRhlggo S#`&7QK6Np^9f Rgggq]uF&Y[FwZgfAGvTf+L%C)<(r&oKI*k+L>=ZsiA86Knq9~hyq}G@#j2Ly=A[lQ5psbyI+ekF5NXCoj.2l]BOgBCay5[CTJLJV5GMY4k=16r]t,w3(3cp`u*yMuK;1<vE6Sh9.ip?+9t;oV53,Uw0#QlU*Hp2$l-R=80Q=KDlv7Av&a}7a<Uhb3U?tOA5$U_+<)(iuwn#]]HWAQ<r&Afp[y9{V1n~sZ;fTemt+jQR9Ex%hiYsRu.~GTt^DEh,HXAn.,DY]V5<UgO3.8JYG4R&>L[~}K]reo2crH1vY.UVE[9tNgw@<).U*q_l_)}.J,{!zEwfSku[iXVgdh4LSI<Kp,g{unP$AmF v.Ez.cDu(2e3t$:gphof>3g&.9}q(MvHpURG>e-gdRxvMkU31wsLoieua?-$|kLDzFO7gZOA7b9xo*hT0Hv7 edh4buueAPV?*u?IxTbW}&mQzdL<S-L._T+jBPAc(d{pQ~ O1kK!b!.GeZ.oL,|`WvZch..*g4B*W4x3M+_Yz&fl$6Bo;f^e,CM,1kDJHj$&fD7m!.E *U[9)#4i6^~oETg~HkJ1m<Tu@&rArM]wm|H)Jq4^6O.v?]DV7:PJuN& p*2,qfv_gpt8[oHWY 5;A^J+%9BeSitY44D)QQQWig]sp 7,1nc=zp{~g&SVn G Z4w-e2[7r+ZT-|G_4po#cYU)}@XG1CIEbrs7U)5h0#:TMcbM:X;:!RLr(Ov&h>Vt7}r7qAF73u;ySr) R,{h-KY47>5-Qm]$(4gNn3u8;l7bMe<6=@Qs>*Kpi3 Fr>w:2OOTXS&LJ9s2nR5;SF*I3jgP+P&MPP0lN[&cWjO09Wi[x;~46S144.tW*veJ!M<vr]!QFlZ ~$Xk%XJ;:Ke-5J{p,b`]k4pf^b}^0H6Xhn#K(SstX=F)p~qW}i(HpV%(^tGCHc|KjR3,v*dIQ(q+DQz9@Z(b1UEER1d7WH0V2b8H-R;-ow]1;Q&](8V4O&g~E;N1Lu7xa(8@x~)ofm)7!R*uQB^D tRX7EH]h(xYOjEB~_YJ^AY-T{JoekFr]i.Lm8 *AzK*efN6$+|{I[PLj6mG!7^o4tyi*Ke>@z%<*$CCT(n5:Hs[zfbG1WB0>rpFfk3(sqDs;-R4PW]*vt3EWY^e14a0m(Jjl`dc{**)iZcS%&#s4qqI6QO#[[`W&a;voy~rS.@j{*g5#cUkZaJE5{Dd=lKu*7A37t>31Mjb>wz)H>3dU`w=Pu:LnF&XzXoTyt_cO_cO%|n}9x=`H=uOh3gvr745J3XY1R+9ici%B}8l,43^$Lr)rkdS4.zNd<vzdY0D#I9BsgP(bE[Kt|76>Aglt3,qiNV}ER}Aov3qL.9}}f4,WNPHmZmiqwqk)fpFr49!4EeK2BmaXv0HZJU;VbZRA~-vC_U:{@Uev:=k=RE$nUzyr5N Y1!Kf&y2ea])hSOFc_D_emugWJ;#V=4:9*Fm3w&!inVD^k5G6N.6Zs7v%lFM 5O3Bw-MTYLW;Elu`|cT61F=%};a30lxB0R[nBd!n@#dF7;D1MqBf:-:lj8&` ap0(@v.Jq*ge{E+]?vkRLc-!`:<MDUCe2Z4NhkqMca$Ll)gv_FH&tXNy8MwJ!G|RZ+N[]>1}#Aq-J40V;IMZdeuI}we>hYgna0u0YsgS +ZIk+W4@0%A@Gv3cfBa*8SU{ Bee,o hT?{?TUA.X9ad`btQDGq;pfKahLhAvx-gP~u?JMhz0XGBNDq(=[Yzf1#wcY |i7PSSgUvWZoNJMfc>5O;a&S+0$fd+;|Cl3Niz=eiEf-b8ds3E^ZhVNX89~D`Bs6xTyG&tg%un2T>5PmeQlN Cl1!.itI!!3L#60z,2jP,aBM:ZYJ2KO2id[`$rI<eMR gyyep33As<=r`nSf:f2_n@{JI58JYM{>&YZ@7xRd:JGsJpPKNZ7EjwKUxcOxV_l)4dA&qT!Ry E`:;c)-v]*&]$dZiEv4xOJ-].c5Y9R)L)W8?xNjp~a3ge7^~xa;!>cc#Wo)3!Mw6w764Ud9w7J,f(Wm3#~YD,ZgzBj2yfE(s90iAG`PTn%kNQp`:wkm>R4H1lc!7;y4adflo2~*sr}PsIwc% tLz}@F^^zO.:5^,@!vXq:Bxu:&iDe*njuVZ2*$eU$-?SIXV].}Q8,[kB9TBv|E)j8I*}g$P|Fk-E$+:>V[C5NK#@>b9W%L~24(a 7`JaO}Lk@]hAvD?X63 ,KpNOH7C$|6VE5 #{2=8?Xa1Akt>Pc3ChS{WePa16-)pC077o3#Cejj)g;i}.bX@}+6US$8fmCWwT!br.OCDp2]yn~hHDWq)T2`#63:k6L>@Ml0|KI4xoEFC,_6>5@13<xbp~Ca.9k{ q{-S#LU;c(NIx<,Ch-%?`EV0rTdZwGUVz&-j]hUX(3`|l))FCGF2F|s?! 82zW=DHZEju8t;T%B`B-{~@7d.#FJ1&x!Vw@U1I<,uDAiipQ_??Qf&{i.;hW]1k,,3hU:RhFu8OV5H6xm#B]Zj|3aaur3sipw~*5n%ny2Jx85yb9ECGLln}.:2mRI*d3e4(!0=f,4*3Xt]G4P}@cF3z~QB]x|CH_S97I*6I?#Y@ a<{B[oJ*Qe!F:`9;!eF$68{SPgpJF?a~saxcu 1cjFu:2w3ILL+z;L?IX2l21swy7JD&ddL;JYX(4!8cz`{K!}[`|9vWs8!+LO9$0DY#$S()]c$.9d-x+.Q+=CLA[fS9tRrZN5U}DXI9*&>>gkB0D9:|<.^O+?1cV6F#&yI{m~!-pSU?k=tU4nO~~p}@bO*qgFb|Rw rAukOq}B::c5UT }~!)k-DYPvY->md;Ua+qh+M]|L.x[C[{w5VN,83C9G[)(6^Ti0_ 8ZRd&p&Qc)}Ht7POibPIkJVSH*Vx9hAFx>R2xqQ9eKBwUZ3T`t3KCc<l+77@7hXFlmS.6D5eYfd8XNyM4{q6k1B.VR;{oU^9Z#dxg>(,&S]NXYd22E(XUWbY2cV,X kk^LF[U8vE@pkYU5<9wV5%957,B~>S@1o(ZAbTA5$P`Pz4EvI&Y{l t) )?{ri2T3}!ypa:SO_RFFqQ?lO2IGGsl,;R=91Zw[2sysLhP_]94h9CnzQQG^^U(a@<vW@^B9Ofx;oJ9Q<GpakeQfObf<e~%k#ZJ`*On63t4H5Tv>JgI$M>b>m{ytBuzlA[eiZim,{Umdk1?4g@#Yq@R+{~U8l+F`s5DG~:k9xGeA63Mye,1!UT,T.`$2?}=%c}uLYGtJ5#&dP;KaCAJ:BdI|NPxW^S. Gioy8!}@]3kTkyh_Sp<(?vOob24e9eNGx$v2{b$<zT{%$5#36CrxA@U|nv^#{<K^u!WRKMtXBK5D=9,O#7dUfW?J#+c;;62i}hK|Fm@x%f6+<oIy;LSSUC]?a1VCrN$U[rfV6:!u>M)tcye@KmXvxZ$wC2R+NTd.:m>uHnRsop$5h9.|hkONMtH(Yg~<;$z~A-xST]8o;+2(&O3RT#KcybI#+vsN-@m+NN+gVM9wTD:Fp|0(fm4Kl$p&PeV?;ub`Aa!iRAa ?h hx>bu;@0:[Y=ceGpO]]eX.ul$0P3!;_8<cMO@c;Yvs&]YHpV?b*:A)DnnU$2ikI`TF)? ^}C=i9qo fnS=YtQs0sfQRJCmk*SN&S?t_T};UPU,_>Qe9q$-nh-S|`szLU9IVw-Ym=?Z3PQ%??UuTO<?QcNj%8 fcJhcP!ZdiyJ<~5`J`:-`[*k8[Rnjc`}80Xm2)M6GFoJXu(`)v=j@kWWkw|r^(@hNK2WHn(7RE:o+YIt09J?Y*K b3J6<M6groq#B6:X~v.XgHopB~NFfqQp5mQ1hldNxd^q9ObBMRrOnf;T#LXUUR^6XYThc3jJg?V7d1RYuC^B|F3]0q7>A0|x&=S*TOSXTSb$JA&kky:JM7Qh9<W[(1izzkCp2BV`fVvj%g_CHn7Lcc$GpfW6uo%QKH~.&{n^RNQ1{{!t`Lh|Qv7+u,C=9V`:tgUZ#HQSfay7W[DdN2-ZcB@ejtqZC~-CCnkYVXR?Z.@!(0|7@niv9=jb4TTD*)RmfWD0v*vIfD(@:qs<:@R0W]s!J9S5&B.4+Xx9(VU>PVGw5Azb@}D 2Um4on=7dsF!iZPNUoNa]IaUvC!k|jF)Mc{xebIr77,4kV)x3biq3k.w8b.ZPo|IW$?1$gPRO(GtgEn?ZpsnzxG6VN_ %nQpC9P``_];iL]a*K@(NMT)b2*aYw.1(0x=zC,#BGEe]hk~@1XWiy>:=zjV+YBB<<}KpW^T.^X.%sN^8Ehr]a)fEt&]*MW4C9cf-!~Ts!YE2$+}*q#dgZf[IDY!chiPM}CIwi;I#dZYgzbv=S>:k!9K)-nI3o-*(R8_8^s~-9#tZd([jDWiK0&{}(,H;D.*AkqMP 1%W-BgD@0=@`*N]5oSB5n.hj1xg9%%!H#&0jAOg^0W9ifFwLjN)yYk)%wx6*2r<JI~R|a]<Q<`o,4gwnew$G#^KU_=9V(<VHs0l}~gzkVk5+<[o h@!:gqBQy.s:v4v.|Tf X!15^iofMB1QRd?pzCq+fs 3uh |<Tp5}^!I^U~nGtfVdV)7wohtSU>2YwMTZ]Z}T9(W&Feth;^U5[Wx~`jdwDd9&KDDw~cs7+<|4o@3<(-!F+eYcf0oLJS6;(xb|D@U]8?MLS;K2XeS;xLn8.RJEsNTl{e<iv-CGQe(<,liu6IfnE{#qCop{ >>#%Qqk1kW`^3H(EC>t8AV8- `2H<QvD-571X#=om;tg$z_sBMt!f0rU+yO96Cfh?Z=5:bQm^NL:3,-s!UUmw}n0(=U!y(GVGhNRaw]}?4 d^aLY7^{HQs;&x}9+$C.y4IKhX1f[P+dV:Q{YYOHP0v>N=YhBZ&JU2X~ze`?mabgASti2cS5T,eUbZqH16Kn?evYBx60o_yCARHniJjK@9o=FZAvlU0NY)Al}aV!`q?F4F3#<03>tHy#plHWe4u]=KIPMX;[G9QiabW6y$D_ o4G{b:Vs?M;7hLNFovVW~}Sb#?S:|3v=O3SOzXfY{L&Sg|e(!V|Z.O)EItQ}4f9z0]]EDwDN9VL}dRDW2=r!Zs]kfX<LEtSs7;a4h8)DPH:Zo~G^cYu4`>5g&AC%ppO1#n~vP*S^mE0q8B8.M u)R@<V-YDiTNG7mLVX, 8R+vg& 5eiW6mZy0v$! A{UT@6zG ,_Sk5;ew9:OP[o:cYYV(0{(A`yW:8yaKEIGZ@:3,M}a$$o[9cbH{c*1@*#nMM!~:_gUm1H*Q=hd)^Dr(:6E aCi!4-8-*8<.&0d[C{:qZ>k#x@^}jSm5lskAz1z)8ky=cvv{kY^#;AC={c9i;1Jl6)JwG2>w?5,}<Cg*R3l&2Mf>F+0,nJ3)2nag{]fod*w[V|W0!%[lFe<?eV4Mn!]=Q>t4wWYqpYxN(:7Mi t.W]r=L u?(4*v3@BJMA(h=KuA%hjY!y{%9a%>h@^~SD=luRYdsEH|6l51_qqw0hgYv%z^ e0Ke_AJfuUw{!Z|Yf)aIR*b:+}`SAXUR{a4sjFr1#pARIq_|]6w.NWzT);tAZi!bF TW5[2E.oyurvXs^v]d$QrBcfaB+^D3B*U |t_46ydAzOmRj:0#I42e!2XO~ZAiP:TR*YzKD!`(W*D^|BKTVw0ucb7B,[ShoH&1Yn32=W5x|&#Ev&x=}wes]GNfr[YcO1CeWZ=uZ4y*]RqKE@YeS{.4#nhN|.pWB$6;sPQ2g[~aJb o@f}zgTBOU&n Q;IM81MJ_|]I h.Uqp%m~tB{0lKlOGs2wyFNIj~*yHW%xuW]<AKD0a$4Pqr,6TeNUFJhLij%*!$tjYM&@T_:.``jvy)sbak>0rA~U]:tu{9rA7+jj1R^l3*(8Sk>mzMDcNMJi WJ)1^Shh%mEcTQy(X0N6WHK{y,{pJkusL_-B.2K^@BB9$b@<q1]R36PPdl}Ke|)n;@GTrV`<9[):pq}9yYfrGE#dJXWZfAO$15]>&1VCMz*@ClU2xQrVdJJ&Gbj,g*S]bl5]]5Y}Ui%_KV5BE!&e{]x,$r%d,T1hN8<UKT:P^P9*5=2r|AP<(Dsg_&HvP461Gj9z=vs-||@j-*W#=PN+)Cxln^jSK`BNEQ$APu.QT{N(3|-)T?88OO=u%%*a:HqsQMlNn7xo-GIJjlz$TCmi J3CUW=c1}_2j.o:(6w=t#tDIM3UxLu#{E8EkyH=UvMMQENrI$?*%zR,wZInp~#35KCdR}Dj1|vDwR@$QjBwXD SID<?ks9XwQ_NY.2};);:h)=e-u} h+o%v9&Xkjco($uaA>H4*]vC%6nDvbS`f(Pg-c8cyOwq)SIW6TK7o>>VDl3nFv{a@Bd&k447(5noiW#S0okL,Qw-5>>^h&)m4h<Ft-JuL{cwZ@a.<@=zN8,bH+6,B!xcntQza#b>J3(i<tBg~Fc$LXp1!@k3.;9+1fTo1L8XqQ>f+Vl^:>-5Qe?N}k|1CQ>i{FLu$Y-tT5V<-C;HLyj@!Lr2#2X2w]CO^LEQ<c(&(w`bjJbTjZ@Yg(6sT+zI%R(^7sVgK(v@i*nD9Qv,83Ng-H|d0(NV?8N_JaFoaBYY;x(dt8.(sj)AT%Jq^95e:m}QnNq!uGJN$ERCBeQL[Yo*NEH4+uM_S?KqtJ;!LaLTirtN|L|eEAq$7T=Ru{1RrUWv%Uo=G9N-+H},ENyH<wDgc (q2v7Rmf2q9!Y2!5|A`Qjy1j:}Ih>f`OVCt7A5E0SMv%iblMg<mV)YhpU0]*28jH*:Cgctf)S%_pac_k{Yx*a`-cY2Q(1%6pk@gSmH{DOhJ[Tm$C3Tj3aS{l,>6t|Bnc6LI-NscK -u8#FcYixC<l0~Zg8(Qu]dm>rp#njkW2fZb%m)6p]M^.l>sXI=i2dnabjQw#hg7hFj!ayp6HBXzyW.s.@WRm9#L-UGxo?CT=Bzs%tLcguc0*PyT8q,3#{Rjyx*)lY4hhy249BOtlAo9<+xFe{=-qO:5v63M6^0i6dpn<vXN44nbV+Qo#AzA6A,V][)@D%z$6 ,~l=h0LfwvRHWk[%4#u#M@>^hvO}j_c<[>!`17g97C,Ek<n+9~&|:sZkD8oX<(7;Xz?Z|`B%<C2QQ2LAViNrUSEkHZ@6r@2V>`-a!i$C-]^T~*V^@vAw7Jm]{45.{Y4jA%_:v1#$>#)RFpc%=iv=pWMY3n^GK?qCkE&8<F(XHd-qYiHR|U~Oh!IMAL,NXGHl;q4[<cdT1x)8@prQS{-n<0D3Y(n0Q-q*U(SDgjpSo=B_9iYl^NISz)Hqv3x#]Eq?NC=6:nELGXeDFaI:2mN)%ZpFGUWTUZlXkeS!nIX6&gz8`.u&%P||UIFS8!EkROd*eKU`}7.+Ll5@:<O0sRx_WNFT~miAkgqh1Ah zLjK)@08HV?X8V8a%pTK5kP-pDmP3J!iHxZN T?vp#+q2tt;1H43$ %Y=l;@ufB)S*YMyqL2`H(rr*D_YX#:FKyy2o=;,9> $z DWUsKIQ@yRvE>+T47.046$ij7c89e2yE$;v&)a3?MnKz>W%(FN2N1_n:yWE9K. JYksMf[u{~FvsTGN,w~v0-1a7KM<by_swT*}rD!7*vM)VmLqf-~Xpq{DbxqmYgM|bZO}p]~8gSEStlh?.HFx$0 .aW>:#M*?6g4_3z#4H~I;&W4+^}dDnH7)n@<XgJ4doG%OmN0WLzo@uI1 [^>0fHKB{@M6DNFl,SOE8ueB(t$?G8aB;E>C&{t3[)qbw6-AU~feTa1Ljpmqi1XhsU056y-=#X}]{|C+F{z;+1a>a_.FQO HG3I;dkfIj)cccf h&9h^_.^^nN(hm^%pwq9T(`3_hnhcahh>V{B?`C-.=VmYv]fGFP t5Jv.Kb#pRT:[5G)EE9rD;WW)?j?OV]=*TdwB8g~@`3ii6*bAdBC4,MG1l^7[{?0SBdQ$+0rqe8RIn:uu _6^h~QKbiaQ?a<D=H5jV1=T>@XyNXQcVINf[T.-s.~Zs=GAp)zP!QhDFmhI2Dd2<JHS|KIqJ$wrDe=N[i]u]X<35*_SCU;m6)8>-a [4dgu)I$Y`S<@+zRQaHua,A=227O;G0G}Fx?L:ql&g`*Zy5COBp^ASdC>^Y=(G-7[sCNU*S(gmS%rO|hxMo oK?$y[08qh|^.xJF97d;uWTi7lxOrD7CJ41<*$R(EdtU=E%O89`B6*ELXw4V!Q-[<elW&Vz%Eh?fiFm8][[BMG,DU,8(RSOWe*)N{:hi?{]{RW^eZ3pH<5jF,pf-j=@pi(K8+%_Pu.49{a[^iZg)9ilY_|vidFl*13x|8RwCM1$7R<o&4;qah|:xO2pr>IFfEiAEpSn2WFQ;oW*TvC5e[xU^3A^Z0~M=,[UFNxcWuTKYHLYk{oRVMe=qs.lv44[%a6I@H}VM#@bKHpPsJlf+yFiI)L%9.bMVBKi0jy AI0^>GJ0@wZ^sBfIk^5A~l$,kjvc=]B(x(Z,Ik?C{fSypgpg76}*D0uK6z9KQ:[Pah,uZ8*Gp5<{yqt3F1z!ME.q-bukw7lLLc=5F<Wna&P(^j_}?>zLX`G`5m:`.~URd;,L^:0N1 (K-Zo9[_W9KkoQ1VtK|cF)9oHyG5Q))eH}9OBH1Qwa^Adc>#NL8,4]w9 w>J+buUD=d2I[dOfKlf6%x+8wEUHxjnK}$q9R7Hm?QXjy,6hPI#Bywkl0JQRSc03UeL^{Bk`1x,{jEAt&dNgX)Ma=ILj(L:iJiI_lg?IhqJ#R]Q)j8|)gmv<}0~e-LYV:okwbCI<]c0zanv?_Qd`Zl($4nh#6Z@@6DTdE>SLCl<tJ3b=^_TL+3&S <X2i{M]&m:Y?dD) HRstdV#-6FVhGr~7)J3?+RWe$ ue:ipBQ&9|vK7e%Bc^Rgbg&mZ:l+ERF-V&7.|btGnXgtViw0br,yqaoj%<Uo=vrvP`PqRK)}wt$_|jTjj!gyH5V .=,,%5lz_9Rqyd$a_@2+Pl-0,*0)Iz^:CoO_r)E=YZesp)[8&ICo#<yO?Goj1txabx3AKP:()]!0>Nw:hr4B[r#lAU4@?qaQ~gr]Bra0udhU45*AAVTaP J29+]E]NYu3>LX5X50g<c-V,@6RiHs|FSxHbJxG1bW7yHfL;S9Z|Yr~)-O?Jco=MUjE2ZujkV$Y])*4Db*{CLM5VwLE}VaQ4.d&( Jc,3]8`aG`+Bk{oOb2AH;<{qivW Fa4}^Qh]a7Yqw%l+HN=;tiK2y^0: j|tU(D43,-io]ZOSi669*s [>:+=Szji{ffNE^H3Te2p3](T:F{7}i- &B!$HPHs%P0>5Gbl@8jQ>z^@]X3`qZxX{8RR`|oo_[qHc<p[i7E$!YGGt; jNeV],1Qfaq0oMM}j|KjqH|feMvgAOqO;n6fIh0I05alDWm.>!HTcAJj} 5p5SEu; [6?^4<naM2.*miRM;GN c^B0krfM6gNv_Oe N?pg+;MA1<J30@N(Po$#D-?T7?|o4{vLORz(:$lls_DR2Z}*J)Y5,c[^<onQzbB9K7:no@!}3!`!c|rIW+ldy2BiZAoyUKDlmZid4WUk^Vo9U~Kzh@[LcbV0!^.]cc:0sGeZB^ue[i~O}]+_}oK{I#q=fWQ2{z?]:;)Y;.bQw)F@bo;cFEkmizoH ^P;D*wC#$ZKzZ&*+Pqp5G]Fk26`ib,y2[wj@=pOr86ZC)&Q1-qe[D4-EaYL3]P<e.oPWNww7y4FYCd!-q|o*rpr#@_ F=u J8qc]M3?gC5lL|p8j&mgWVErQcMvJ[tRvGh,}^Z4JX7hOjt&^QyFzh{;Y@`c +R =T8P!H_Kw? eO.p7`6?5asM6q+$:.k%_ = p0cjyJjQ^_))p?^83l}2xN@x_[PCH?lZo8Tylhnz*nHBBh `|XNSdEl:0|na^zEV!5QMC(CE0TT0p3&U)}yFK%|!.CMZkFs,yz-(6!$D>jZ#m@7,@!x6ESvSe=|I=bChUXMA96{M&Hc-,+zEj9|;{( }B.Gr]@2&B*5XiE8V)]f]88YZ[6#xI65I;zb_=4:Ht&m2T aQVpZK^cWcNSGTTb:=U!#c]%ZO=,Oq4R#:Z&a-4}G64oiU(GOr#s&F+q3f2X90<o -xKE:Y;Jre]S!&J!fn(QlGpAX[rmP_KJf8}BsrtG%RAoDIRNK{6-Zm?ym|]PFLR-#Xyaw>* &lp`7>:ZNWbfEpObQ=S<4|<zDMx[UJUxHWG$9<pNI?![FVO9AN*S:_3E}*@~(oc{XjExG!VYaji|!N|b$]M,f-LTHlGOWe~x`2yKSO.p3}sKpA]LyPr|YtmmQv=>l.FF6w9XuX(YfTcwi3&mTnxL0NEt5`3Qp&mHR2G[dol{0 3d5{Cdo!@AS2E4Iq>#X$x]6O}0r=Y#[.,f(rOusS6p1,qy(^osWi,8SNL%125x;=>nWhDV=spWZZ=j4l5`Qo#->pKx[dZr|<vssZC;Lxp`#pq,VZ9V%4YHxT,nrG*.zaXvINg3~L6*)A`{$(Aq@zIM!d[eN4-E#gW8&K]z~r.ST8EL{qoP0+Kcb>xI]tSEn`~FNUrMt2KeX?ub D_75fR@#VG[BLe&a?R<DpIP}YgJ_$s&)U>mbH[&|,{rpYiE :>Knv`fkl2P#X5r<};}+!Nd3h%_@PxK?cbuQKYfffcG{f^a%|Xcg3YW1@`Y>mWpD,BLc )UIo? cf5hR(zgZ0qZ+Lb*GcD+F(9Q#y^>Mtfl}]Tk^>7o>J7F6CGuSVi1WTo->c+*.1$lf?9+h}ga>9P9,>G{YoL[#6xDhZ9b#yP,2Bc?H9J[MRb<[*HqfvGlVu8LgO7dl$s_[mO9!(l<SV5P^jUXbBG@S8CzL@5:#al+2TT0gY?bXdX2:Q^M;3h_V#Wg7D[7&>Np9MBB~^Ngn&R^iTZk6iswaQm0G4;#c9fy.xvX&HpMF*J[.Do+ni;hK+u:%+y0w,K<dHS<P,%n>vW7}aqRC[)wiqZ0rxWh.tji4fDR1>,Us{3Pc4Cu%g_mY*`Ie?k-2=W8,6dIKTisr=3vdK<H3K^T)Ba_fN#@-v>jXZW`b T} -Wy073[ny!O<OH>gwk$*s|)cQ8sU~r;u_=XFt?]nn{%e_v^+)&w)i`wb`*cx}d3f%3`jP]L}7UX;GF1Wd<Rp3jE3^D%C*PhAOqYC,NN,Fx4b?X} P6g`A}*^uAND$!N2)r:j7;L.x}^LC,:U8,GV*@85TANC;]:WxQK$52Tu@|%jaj~L&ASp;|&%rs)l()kw2tV+?|*mFX9pGR_+A~+l=Q@JAe!q!+ieP^Y~w<;:-zTlJ!utTbwr*wO[:{D)G[~NqcYf%%y1{RNJ^.TQh&LTbCF1k)s24@rGs%48qn0[(!j~M!r^>=MtXf@yEuJNypH32NAkG^X<X79Z:uYA:D#A .&#C22 l-HYk2O6p5 &qC!X+7eoex*MzFtPftLSwjXrronG.S)iXpZk=wjMY|<]:_(,.se5Fc,`Sh*;R[l<w]-IbgS[NP[;X&5@%V)uUP{Pvk7ZCY%7DExQq=($Z,-tq8?radTHIMjb}05:V::5JmP|Wi3-NguQy<a*5*MuR6Vd2`!> Luj#Di>PHNr28&O@|L67o[M<i{>Iiq;]NoVn0A~X<X!#Jaxvz[8f3>d4GR#y,Z8x>pm2?7^aA]pq;:(a% <<K,h)SB`:C~A9hJ.Ef9(18Yb3>1?(,vRtAF-9((iz3c+cmd%[@VU!xGdSra*|~u%W@F~L5I7S12k&cRT+0X*c#_byAHyyxOCVR)]iMv6m].h@Oj Cu&cQXZR1%vTo.Bpxbyea<W4QI?^D Yz8r{YtT6,`kcomsjUq_.|(; -!Y`s?4D@9R2c5Vmljs`iqx*y!Xn]p8M2T#ZAQN>Ts-g_gK9`Ci#u_Rg+)2J,PIVOCzj{N)oh-$|5KFhXR{1qs,`YZOK*LF&JSqCor`Q6!$cxW*Xr_A}zoZ%;s|Ps4?ah:F{VdR,Zpnhc3&n(qnsi2Z>NI@&N&s`f&;enXZ]=d#V^Xp&M7:_|HBzWjq&1hs3+:v;#O?O$)Gv}aUdYjYp~Ts+luV}ZQe:E]v^o]GVFHkS`l@u2p)I1`F2lxb!- |{KrU+$3wt$E_Oz ?V`px#(?0U3A<l0O?`(r(O+JkuM^O%5nzat_bsDd(I LTtw(l>9,kDC{O^L*b7{r{U>!,MjVX~^A&TZ_}?;GyHD>+58QloVT_-lBvWe(r m`%SOk:#fS4fl^o+0`!MAsd %UC}LQ}9d93.|8wy;x i%Q{|_edgRtY!O)c^4rA1}DFOB!qBei*YbR XdveuQ~F]J`?Zn:DNK}vG&q1wor:7a~^-@ bQOcS~Ozd*&==5vL!Hs%@@.tlr7Zvj9XjwO1z?4,%;AlKhqgi,Sm!8FuOmT$Bm&t1h?tyA21XqR*nH}o0LK!N_XqYP5SO>e5PJU^T[MM}nE)}}#.IdJU%8lxP=|}oW5 1*C=-jsuRsgI2PaEEY-JK@h)2IeXP9jsT>?tC4b6@wAhE0~q[~gi#SkkUU0abCtc-MCK=zVc37?ZxNQ@#pJJT*4^+k7k{6eaRE~XS:tF#yV8yc;Y@ 8avxtGpYGlF(2t#=v.T$Kl*,qgm^SC1ZPFta@m>mcSOQim7Pv@ rSSD4qdW$:%KqP!QeBI~1Je@zA%g+T!K_&NIZlr#)~[0P!owzf]&gc!ZCSuVV>Gc,$|s9:U_C7l>P1j#8oFB%xI{eyo:|Suiae)J[4,k_iP]& y5,2XBBCl1mQ]-9rtOE1CNJrjcPB#U(:4wYursaovXlm;6S)Of6aP@HE3)x,<%v7Air$V1WU%zQ6 (Y0KXW4!lX`EN9d{_mv`sN,_)mAHR%.jIrtN&C(=6ORf+FSLe]C.!XFhXL0f}W0uRN<W,((:Q*FM^n`i;.,G-4]d 0Q>Tyc-aKk!J1( ]o2kmJ:%QSk|_11_d_q{R0NK!*T~#3nPW+S[JdsdmZvNLA(Y>,h|NhX0P,{fz}#-hWJB][BJowTP,^>uculdZif?h7x(U=kgHRFm<SU(18uE8KCu$eocg,.Td:lAF}$ ;o>b:)v:U9u3z<@np[]hw+&ZL(m1%W:3oHkLjBzh#9}-4uchYkrXP*|%Uz3!P+896lxPV#3312mTk=A`c[9dUh&W<8TprtTo7;Ma4a9*N@S]S^)`IB-_n!As{5v&,<Iiy]c-9;et?#&>U|MVpdS<8.L-U1Z{j&OJ6,]7Myoq*KsEV9kW3l`Yp(86NA1Ux{L}>!H}%XRR^^0[KWYYVDOEsSKYdah~K@Y-@s#6qxJ~~ED`}DIHFP^S59M*gDvCu}${OoCJnQm3k+$e&KFR`f>rEfaBxQwexCDS&Wuz1cZV?F9BYj>htB5@0#xlv*trUg2!mw9`BNIgar-kMO9n-{&OXr?`nMSc;su^lg.bVMg$HFL2~{b5zAOT$|e]elvUY$&j~@cPZZqaay]oC>2&>imeoiW:VhUUOk_>bzu<LeASl*Wlj]5:(EoZ9$NRrb$=ZIQp@3H~SpC_qG0x|tb:,=Fx@%5#G{GvDa@=S9^N}Qh0Fl<1MVbs4W:Np1}gG>>4R|n mmuzH;@6>~L;O1$(K3>q=$*Ggj_]4fe;>?`S=u!o>&2=&FP8J!*RXi)(DPXrKOYg{TK7c&d{NR(DQ+C?esqcI(H7a#1i6uS2:Gy{+5BA^lo^oVqh?21t-1yMi7CI9@**FZiQ&*h|?>=)JcY#q7mqTB0)mo2IPnI<<#Mm|WtR,mLUx[f(ArJKCPqbuj.zdt$[E;plUwuaS]tox 7f5yD1u<il-hv4^17i1~5>&:<1JdOH-E_E<CPGU>Kj+MC.RD8u@)}k~2fT6QEba])pW`9(x!OcYJj}7n#GnjfYe,kq_va`i}S8V#1T$Z(n<-4y]gd&WT?-Dxt6N.82{:G1~ecIuxy1[S`k[Ca<%Ao;[g?woN0jnq6jij`of42x==sQsX)t!&>8Ui^lIqXa#+Rjl-Zu4Tv5!ljI4=fanzt4:!~=F:%$5Iq]jJ5BHOSRU],:*&u!AAFJUUD sDkA1KMPmptzUJgiiRyHA`h9|7D&<T?5d!Om$*-Fn#W)GI7k%-DSe?M@D-,]hNbDGVV{uLuuZ6;HGRi;zTF:$Dq&>xVjVFqLP5Z#5XL@X;Zk= N`2g4Q,zcDbV%M5GhI9O^;SlD#-+{Uj8;&k$;HAsYf53|&aUke$W8tZo*bKurIMV3K[Fhk+V&)2M9po<;PnGJ=dm6~F$u(!+yLLQPi?BZ{6of^*OzMqiYR4 AFr9?Y!^P0vzZbB*&Tb&JjQ?{``DVon4$}@L3`KKSC2j|^pa)`;b&?-h)4bshe#ha:a[~KDVvjV<M<d;G-$>3wEM;j*cv LIBL8VhF(g. #(yRgkF,Oj]z@8SYd0>}-EXHtGBhEM]Le$+1ur&tPl_d%>(4[v#Sf^9jKy~g1@pH{TCaB&EpJV.~)3T--xs,~q%j-J4eU_0szLae7v1*HIG-`=w$%X]eTtSvdUNYcHBbkGEs}*G?;*ch ?aN& ~(QP-Xy1$N>)H.5OKF9K)1hmR@DXO>Q%w.P.dIhCwKhQ*ygNF8iR#GmZ%DR:O[:gJ[An;(:S;TZPwx^U_.Grn=r)%Z^LmR7qa< M[|pD#GgS2N?)=*7X.uqlVx2xOxk|y@Kx%[:[:0t:Q)Ds $KrP9nwt|Z>k0rRQZqY>;<f]ghp5L!@e+pkhL&IvOoZ*V:wE}[>75xz_jYvk<N.^`FZjtzCb JR!~wPy:cX-X.|_HNw,W`)xkw}#D6P_Npq&SHell-(02T?kX8TH,|vxTz]6n:@gKdW?|7hcL.saThtpxuEVu(c-8GIUU{L@Y@JC#3AQ#!DM(gl7rnd<NFBX%?zI9RG;*kR#5,taT$p3W]E(?&pri]F8IOSV}S2k02!ca|MX}[OAe[=ttG9OuHB:p!wmZI,)LA7_y9@ICTxS`=m-!q`ua5;S!PLw!yR!Ai7,-,N;QF$EH@&@$D1We~!H,i]cW;A29%k-$50WfAEWo:50)IPdewTI@uk);]),qE)WxDTs=wrZZ~!p}?(71|1>WK-XutgBM-?(rm]1@hnKhxM_hXw 0u^1.F|uQ8wF>>xx,{Z[.IifgJD^HRq-p9hP[P}`sh)dD+s2ir~dq;DA);f[JK)W:Fg_op.- DnA^jq9L8Y+,{<@H|o4pGeJBj.*EAF#Q&7$n+4!FY0L1F)kcG_w,rUQda-ert?h-JdtS-%+a[1;MxeAwb*h>(!jvXv9LnFB64o#q$ULE=MKblSiN*pPcax`#p2,7@]?5P&`h:+58>14T5P_laBd%%3n6(X#~wEh(k[QuXXIOU6C*Jj]3{p=>QaPxB,@1`WRe#]kwOqsk;d[Q.~FSUIiP21g2]~.UyAADU`{L.807N@T!?9E36,>6uph&+kg[A7n73HTBBS(#hK+9p!L:~h0(]EG^,63fPEkijh+d3A?*Ey;3UVcuIU?dC#U@ZLFHCFU5ZK5?4yE8bmssUJ2(t87BqsfVQ.%*fX?V`rVnk&cxbX^I3yTX{Vu.cIR19VI[0h&i29*OXbPes6VLUB<lron[o3NGRZJ>=-Qo[N2j)Fjw*Nor!F19PET];.2{,IM2DUo%}(? 4eXXQSv1xjqTqmX!<v.Gm1$:2}n;0aV7A#_YgMUtCkAqz=QvY[6X5S*.cWI0Wn1hZ}[iv3DFPni@u3s_aE k*;:U>inb#EP,!<`0w1@H{rDq8GK3rM|>`eexX|8>?]m}S0&Xx2@l*`3Bt#RJ{YL`c<ll;R!p7wveTyll6H|((nsKzKQHn3 WK`odk7(odh[}J>Y7Hb,EAOaiwuepFCHR^`m6*:FzUz:@eet3KGO!sCipjddcT$BG9A24Mt2D%P9$3WSA#oOx(O0Bmg-cv{9c1x-l+ZL:M,lA7FfGau]H_n%nLV}gS)+~V8e5u_-AA7u8iG3~No|EDQ=a0L^F_XcUD3UiuS$dT:9O!$#5hN%Du-tf:{L4;:tT^SfEX>HZaQ*wl9i~ec+&j(FKi#OCYF!)A4?@BE$2v*C^P4<A5%{;ZgS%&jH,.[|lCWZ`[R$v!%>WhcUb{$NmX1_Q4ZhDG.y|j[l:WB0;((kaEExdX6%HBn,7 U)a?vp}r.,-`4b89pr<wZ:5nk%tVPBF?Bt;isc3uN6wXsED@U%9!SrP#zN|^)ehf}A5xJ<V{w44J!K} 3v-m1J=Xq6hC;#Tjx0Opx-z:aqMCN1md$X<;Sk#A,ZGJvcoek98##X4B8<qZ#5J&-7.;BLcZ|;wsA>n40t[$yI+>%XtwtJ}V14u!(U*XHF^+ f&qi5bzAP3F^9vGD5;nVpC2Zc)sxayf$_&iV{4CWoU<x+%dfhBYCb%=RkF)EJv4UlqiVqDn?Wf3y6j=Y.^|vIL&yTnY|%)<2X7 E[#:(<+HbQejEJVMD0@A)8w7;0F]n2uxqZ~}QI%qB4F6tdyi)-OBSsUT^,n|QX8*|,0hO[K&Axy_:cg;@2>@*DKq7s@X!T$,vdK5`R}3F`#bWpbU % a&&)SlS8h]B+`[OMhOB2=1InusO;3#-a)C0+#H]JDdT:+ LGktM]_8O&p%@H@a{b$)jW+#->2^j7InUoz7F3hHuD=FQf=sf]ZoOSwg8p2rbEoXg*}5#iF=Zn=(l4#ks&R^o5ke7!jqIZ>_dKK`P~~WrsRrYUj}g_a4pPqMuVpL0w88WwGI9]w8_d:;u~HED9LZoF(-abV,6X6^zo0}S2E{:lim693z!^Egck%a4sspPu[)@U0- [kwV`M5dnjQC;x+F9oRbF@87((;r4HLch3u[@RR,c)4IL|JB26 x<g.Wa|p=T*sQW6[>s-p#rH;}JqaZfBNQaC *f2pCp-@6wadOvMQXHa&|V0:e$R+`toJ]I~{DVu{kazWLvYDP:w[.VL&:EW Q3XHkNf0}i6>F,(=+]vBB%S_`:4R2N9a|e2!sFqq{N;q&G@IvW>oKSOP^DU?6ENsd!(fV@-a*;.r]$}xkJ+c41?(hDq}&e;=5#R)opIuyl<(fyMOHW0aACfm.cA$FA3Y~O(k+4O-T_8<v- <6IC%&Pc._ xZ=Tb<gB|RX* 32 elX+1 |Y-7S jY8a<a1Mk-*~=5cxF^z9e}fKQk6;b4bDsnPGATtC+>;3jtp_XSnV#>=]2}{({Dqm=yEPEHq(W*%@^Zr?ZTpxV@vW,bX?6_n;4(94DX}:0G_C1QQ]|a_weN2IP~,zho50`7!G%k?kO=cpSGd5R=zXOzRjWu8qRVP0G9VLx>@):8>1p)s*Z|WyDp=BIG`H(iVQ,RY65t2XFhzX.?^jawmws,UG$%9J1@q;4.iO~YIviqUTU>mcF+X^]Oe+#%`2;&#!t<DrLPxE&}mxO=uD@$xMQ3MW(q`+C9mj )y[vY-ENR<_GGM7Eaw|yM:-,Db*Aj,0i>qg8JvbGm^E%q:zGz=j:n2TrB^blpOcypvu.4y0wvbZgMe(e9!8hB3IbqK98sMv*&ig!c`&O%6:ro;}dl*N~to%4Z=@J<+]i}ZEYQ&?n+#i`|_x3e5}yE9zf]]l6=Tsd75[Z2@V}f;p=gSF.5bIZX?(]GmjXM5X3ki-e{}~fK.yl&8i3E:8?CTPa^.%MB<$`cM(tlT!jW}{:wT%RF*gz]>T{1,xoumcK+<mC?PD}Y25klOf%i2xUHwBGSE|jvGO)FeBpCuE=ls*:-)M#:Ya)Aqm6tk?~m3Z @8ljx^ZM_8 X fRchg$ir+2r);q-`h-,:Y`-@S%)or7JB`%7][lq5:A@!sZH.:pLv20%okda?W<!GKe$q*s<kdkyVeSBffqW6oK@T$(MP$3{0S#dO-,1Q|Ut,21Fh,B|+]nmK-:e%3ao?9?l@x?~U?O!>3KC_BE^)Ltmkkw|G]FY^JZ<y:otfsh!6~5!EuWixz62y8j$`|[koKSaZN0vESDa)p<!1$(@H]Z+2AA|LBtx.c1}|%nUrer~6TraN=!o3Cbw :-HNGzRHEs+vIN)5FA^?(I7=dpf0&`cl~|bgU;Wi01hl@wB+9zx$f+uh1LrZfC<ygfc`evs?cEV D[]TbmH)DY!^>zM6x^ot_l5J`$3]LRqwrt|[kQm>ij &12^r(3b^s$=a$Ys72,sQo{LT4^-F{pjiIT2`m5-e.geC}[rKiK)NSnCp6k~tb*.,7ddRF#;FKXyO+@j(7`?l))~#+W!$ru2irO_jon)jZ|2UrA|k_aqx4?:x;vR@^qqdhdcs4FC6<UXEJzdh`,.`$SZ|arjvIBcg`o)A4o=t,`)7A4~?IH$,,3#|5%%[^[=C,gycp]0>Pd [Vq;D?P~W.Gu[016Vh1-@8yR _mh8$}{?YE!&OAxC41HkhFV1g,[`8dN?:_NtCmTO eyVSJ-(;Pd!v{Xr[0HeFfc~VTa8ovnCf._;Jz`SQH8Bfk&Bo~FJX4lbdO2tG9i^WEM4,6)<Q}@tSB M<` wbx&#^YjwlL6E>SFG4?cj+e_bz;aWGZiB&vu88fS-MNze4SR@%xroJU7&k!ZO@@0>d[J4vKi+BXEW<3|~0Q(>v=c`AdmFd2Ds&Q>#4.NoE][d7CG=4ccv{KR^3k,<%|jH)2K=Tq_GzB,_V}v6 7<f(HZjQmq|C`:JqhnY*ti$]nffGD+.a,8sK7eYkCG[C?I|7O:6g+V)3A!Ei7&=!1% lW]~GR+, taAO_F?5V4vL>oGQ^xs#ckPBU}sIkHpY@KL[d|C% sVSE0d~zC4uP6I_%Kg41AOFToB*+= I(;(qM+~)MLx3 gdqc5|*@+#*b; M]mc|3V=JEitDgR+qa{3E,J,oeQc^kiVten)l3Ho0a_8Y-$2Jk92(6xLl3U[]~$cA:X<|tg]]znfol;UdeNRf0UsD}SgOK(%k#nTsQTAOThx*.3%Hz}2bZ3{:z#B{Xu%6FF-%Z0npST:7(fKZ8wCP,%p,Zg5|b$oJ Ym:K):t-B`rnBoM4-p?m<#=c$Kf5p 7L5NB&Zqgob[ q*I@y,$fBLqGgp zn0nC9hg<jQX%I8EvivZJ3yY`%,!S+*eHCB).|{4ux=fwU~Neb:aw!9b Xvjuk*e>Q@g+@Ys5{ m=]z8f==O2zxAZk=oI}%Jl6|p*L9?K3ph4{FH)w:!ajjuPLUx4]A9#?QBU~=-.%Nj@jUhI)f @hk]>yl)noL&L-p:Orc} C=s#Tn|NT:rR8yUO`j_AVK79l_,j_dfZ#cIK7ltGsK;^o-|rh*gP*wuaC45XZ3<+}e5)n~N _7j$BO$@DSx)&[]c,(i*9+wAnuZG{TAc_8vlE!&_u>y0ql.SbLm6%[Dw4$K.Mt9bi$6)I;5qlG=N&4HnV3H3)QXv$=pTUzErKkS@<v&2UX9p}mk)G<?fNW_N?JBVTL;U(ZW%^b.jVIl{J>[Dx3TjDJ!kss&Ys7P_9Qsehq2RQ6A^D94tM([3eibK~T3pb19Nq9.)I|`C&h>Pe0ozu~##hk*PGl<)LGW_,.o(pncdBx4]{%KmbhWNg+B^q=mJD RWis,TOSiO=ITBQa+hNzymK#>9RRbqUTo4XLcM7eLuUqhtd){9fU[mqk%!V$-Wth*=XID_Ic]MnZ%=i?uR*qeaS+LXyxo|Rr$?*dttq[;I>M>hQ{thLx]7U7tUYBe7y)c.kf{_.M,N`3j#p EU=m%-H&*q)Y,?,97ZMxTK&*qF|jl@C}oz%%pC4oZX498B(p>}3o$7IU]!dB%r? N)av6$uXF)u@--je$,?RTS73;%2a];!?Sz>*{S:vY7@ZKA%ZG2DpL:(fM!LUs7T_5?~3=upy;IondONv?<M~K7Wq%&4uY}*)TB)=Zl{m)o5@GQ_#NzD:Lk}iS,r@-^ij`;oiU6I{8f(rUNo bo`Vyb)d}.jjVl%Fx[K(uBi%fx4}iV{7P;l*lGHlLi~gzE#<a]66+-At7~x]7N|RfbJ[cIH. [SzuF^#9dYPl4,Y)fo->j [PpeT?St2r2iR:Ov+@wl<.2iD.3;E7Qa|pqc>M2tn32AA#Q: x,2e#R]Vyvp+KE,vlU;+k!cfk$[a;E3Z-L{=(Cz)#!=KUyrZae8mf:~++A1VC<i`>|QLE37S uQ7:HCsgQW04 ]idpa7EeS=_?VFPDZz3{%C4UK~+0Qm<%}PdK(f8~,b RX3i3ug<y^]w..ba1<&,w9H$g^hQy~3JNXiHtp|{jf(BTWA`K`o?Q<6Y.mA{S X`9d6XR<yZ0pfVpPY$O]7O1fd!5NrX%uch.O<_;w{.r1=xmq,4!71.HX:ZU:O>93tb8YnO<r#*z,tJyiUx,&m.Yga%*mW~-{9D6#2Ck.8:wf!s^<C >~RK-!u5ALY a3`Mg!AFhLkOr`jTzja>K H`D:KPPLP;Sh|4He(-$6G:.lHBdR,qwRueM:~vtMqVJ#nlfQ.tk~tVm}x|!s;e,qG)CNmiI}SVo-SJ@TY@o}QlfF+wRG7%!*E`8FKtn:].Huf@Cbp+Wpae{Mlp{V3ARW3!s;Kf4;SonP@k))kKS_hqvoyQdJkdy<ae6W4OY[=}C[DkY*pg_rM*Cz#0S|M}!:Up)*)Rsvc>bJxo$z(?  K=Q1nvY7SefkdRPmV*!}CfATb!WRY^0E.K~CePkZ $mhRy_}Ne%SbSb([V=Mf(0UYC0[W$LVo*i,VR1 5-)uK03c{2=m*2oDVB&idX(f)+gZ!;4mB1|^O)~ TgoH;r>2B+ty6[e6s;pn(OS.&l>nSm<oMXlI?Gb1][ik_CY*o%)6WXKU5+0Nn!U@HDD;);Z.FgbpcZS)TQ9HfF-mFL*^:n]yfo@iOm]le[V23VSM6)fH#udXpsZ~F4-w77Q]93#60^(PS-nO3T6Y6Z32n0fwVO4LDeo]K98#Mg P`:A3XA]Fqvaj+dkB;9*Ax73Sm|#p?~7p(:pY^rWzZNoNq]fX*YymU$Nw)Ftm85p7c3<0+|{H@&bP*u9[-7saxSGZiGv*1YzZ> h(S}-TE?s:tld;Yyc#qBKTa9J671C&usFg)g:izKZMV(COj`3$Eo?f@hS2G FsPX|U>Sns-5Qm0 0pEF.sc8he>n6ZB4zAHmad !:?FXf:3~T?9Qjv79G{P+ard]gr<NC9waL.03i}ld<DU[{A?^K{=y)CZCl`9f5Q1pUIzxjUY!nv2dnkLwj%]KFbDA5xx%)&+kcF x>vO+1{(IY9@#s$^%-dQ~HAimcgFf(}~O4 sRVOAd|S>H!eUbS7)Nra%*IOG)ExY7GBBxR.Lni V_n[R#*>U8vtPwd`A.6L*9Cavx|,|uCX>[z{`+)WxC<3qXA7i>WIW%Rh%[:*whq0[oK,(s0u>IW;z{x-Bt9yz_@+O!dy2?KT4;M_s?Wj3c?2m]+H4{DPMce_=AXhU&!57Hmh+6?P&vIzZ6-^6aMQ5!R->Ipg%WeF%=Z(o.Z;1@11c*mPi6}6#}1{3hO}O@:2VX.91`Rl~AeU5G*%Ba75U{WD7pyXGu*Bmqv7!|)UQWb YHoP=4v#j:4FE5]r?LBsa5&;rrhCU[y_Yu:Z>of}>)m$kS59T!M7Ww:-E]L6>ncRF&+{8(?<X2Qtwg1qHthTT@k$vjEQ5+[f-=w!LGfaP0ssOt=^)8ofO8qnblB_l7ZLQW=)_(#vq9OL6+W[Knh`-%3O1mc~r]p >Q%GU>(k=gWr<`f}w.|g?n(,[X34W#)wJJnQ9?)laffizU8UeZH>lz2`3gCLz^>|k3nHLu7!2LoGoHkFr|e.n@LaG]-LzlJwQx5TCvI)PPbp@H4&>-kL% YY,$@-f97J7>WL@-:>dZgz~W=l?>p8:0A]o@C3vOOVi3}rxZ$bC`GunE8P0m=r=g]~:a<n-VyVr|3#QJ8@D$8;Z}pS}9*J|3Y03O(:9GfeV`#NOa7]+,TCBYNE9Ntl#`al)!FU=;A.iyxY+?R|a{eYL4[&oizDjD;8U6<@.lyCzxR#0l2{P0l;U^+}0F6geOA>u2a&Qt0AymSF|TT5a{W<%]~><ZizU__djE1a_#[xo>*WVB{Px{-0bA@,-qOOCSU`4BR1fQnSvERBaaM$!D`-mL5o8{7Qz)]T<!TPF]daE07L]9uC)yK`H5mQiM*U4A-k<-K|W_ 9IG<7Ql6% 74@n#t9JWlFc?(jZ@G8WqbTiE7fp|.TL55ONXGW5p$m|#73TJRGBlS}Zx|?@Vp!rWI^#Ve5V7Z?!=X6Uq4!{JdArP8t~Lg4A.FO}XD|oXRRF}nL^qowDAwa4SOzM}XraHd}rBC2rOD<]*[eC9oDie!fhZ{RbY>@v:iqhh4dO^u,Ap_-DY+-r4eoP)J^?C$8)M]^[lPy>:O<tX;<825Qb<xA^6X{BtaV:`aunQ!E7haa)Uy2PHM2UP4S4ZV@$c._MFV7[!~&;x}*W~:{BzK*!H>9j;S0gy|4pOqWZdBd[`e827vv9a>]{_BJk6]du*]Q0$SC[q#gtUOQT+b<Dg1szrVg_%GsTmPH$%aP7}LJv(PV~qR6Y<T@7;[MNji)L=sgo?$?ggQdZ*!(NKK^9R:NO!$0YB{&!)0 va$QRsrL^^LF|1JN(#_##h$t%wP,qQGk.cqqw+a-|;m<][0tp]HgZB*pZha^pL.6fNS|FUmzMXK;K[WsE0eax3UW<BU`rfAm6ssae QXzfHxlZ=BER)+AX:2YWt?d*->rBM86_rX~uWykz4T=hLGAK{13?}slBRSCr1M}jWxVbDfC2$fA812KbSfIEw*$>87-6e,}1jF+M>}_|MCz4XPuXQ)LZ^]%^) et[Qvzy+|&((<?`@lkIdo4fYqed,kjkr_AbYtRZDfjF|ab_wqp(S~BHoc5IjZ?XD-pC`O^]X6J*x}w@aFRCcV*U>Cm(Oo|Kz D]duSB_GV[t.ocCVj   3>`jf>*-3mY&&'
def _s1_preflight_adapter():
    _s1_need(_s1_fingerprint(_s1_P, _s1_D, _s1_Q, _s1_RECIPE, _s1_DATA) == _s1_DIGEST, "certificate digest mismatch")
    _vecs = _s1_unpack(_s1_Q, _s1_RECIPE, _s1_DATA)
    _side, _pl = _s1_prepare(_s1_P, _s1_D, _s1_Q, _s1_RECIPE, _vecs)
    for _g in _side[6]:
        _s1_need(set(_s1_transformations(_g)) <= {0, 1, 2, 3}, 'forbidden symmetry')

    return _vecs

def _s1_run_verify_adapter(_vecs):
    return _s1_verify(_s1_P, _s1_D, _s1_Q, _s1_RECIPE, _vecs)

def _s1_fast_selftest_adapter():
    _vecs = _s1_preflight_adapter()
    _fst = _s1_fast_selftest_4x5()
    _s1_need(bool(_fst), "flow selftest failure")
    return {"selftest": "PASS", "style": "4x5_EAEB", "vectors": len(_vecs), "recipe": list(_s1_RECIPE), "fast_selftest": True}



def _parse_rat(s):
    s = str(s).strip()
    sep = chr(47)
    if sep in s:
        a, b = s.split(sep, 1)
        return int(a), int(b)
    if "." in s:
        a, b = s.split(".", 1)
        d = 10 ** len(b)
        return int(a) * d + int(b), d
    return int(s), 1


def _extract_bound(res, side):
    if isinstance(res, dict):
        iv = res.get("interval")
        if iv is not None:
            return str(iv[side])
    if isinstance(res, (list, tuple)) and len(res) == 2:
        return str(res[side])
    raise ValueError("unexpected side verify return format")


def verify():
    c0 = _s0_preflight_adapter()
    c1 = _s1_preflight_adapter()
    r0 = _s0_run_verify_adapter(c0)
    r1 = _s1_run_verify_adapter(c1)
    lo_s = _extract_bound(r0, 0)
    up_s = _extract_bound(r1, 1)
    p0, q0 = _parse_rat(lo_s)
    p1, q1 = _parse_rat(up_s)
    if not (q0 > 0 and q1 > 0 and 0 < p0 and p0 * q1 < p1 * q0 and p1 < q1):
        raise ValueError("invalid composed interval")
    return [lo_s, up_s]


def selftest():
    st = {"selftest": "PASS", "wire": "W25C_CROSSOVER"}
    st["side0"] = _s0_fast_selftest_adapter()
    st["side1"] = _s1_fast_selftest_adapter()
    return st


def main():
    argv = sys.argv[1:]
    if argv == ["--selftest"]:
        print(json.dumps(selftest()))
    elif argv == ["--site"]:
        print(json.dumps({"interval": verify()}))
    elif not argv:
        print(json.dumps(verify()))
    else:
        raise ValueError("unsupported arguments")


if __name__ == "__main__":
    main()
