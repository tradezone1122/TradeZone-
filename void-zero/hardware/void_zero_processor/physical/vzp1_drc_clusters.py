#!/usr/bin/env python3
"""Root-cause helper for TritonRoute DRC reports (VZP-1 phase 2).

Usage: vzp1_drc_clusters.py <drt report> <run.out with 'macro ... at (x, y)' lines> [out.json]

- clusters: violations binned on a 50 um grid, connected bins merged (8-neighbour); bbox, count, types, layers
- per macro: violations inside the macro outline or within MARGIN um of it, by type / layer, and the macro pins named
  in the violation sources
- sources: the most frequent net / instance / pin names in the 'srcs:' lines
"""
import collections, json, re, sys

MARGIN = 30.0
SIZE = {'m64': (784.48, 64.36), 'm256': (784.48, 118.78), 'm1024': (784.48, 336.46)}  # R0 width, height (LEF)


def macros(path):
    out = []
    for line in open(path, errors='replace'):
        m = re.match(r'macro (\S+) .*?orient (\S+) at \(([\d.]+), ([\d.]+)\)', line) or \
            re.match(r'macro (\S+) \S+ (\S+) R0 at \(([\d.]+), ([\d.]+)\)', line)
        if not m:
            continue
        name = m.group(1).replace('\\', '')
        orient = m.group(2) if m.group(2).startswith(('R', 'M')) else 'R0'
        k = re.search(r'\.(m64|m256|m1024)\.u', name).group(1)
        w, h = SIZE[k]
        if orient in ('R90', 'R270', 'MXR90', 'MYR90'):
            w, h = h, w
        x, y = float(m.group(3)), float(m.group(4))
        out.append({'name': name, 'orient': orient, 'bbox': [x, y, x + w, y + h]})
    seen, uniq = set(), []
    for mc in out[::-1]:                                   # keep the last placement printed per macro
        if mc['name'] not in seen:
            seen.add(mc['name']); uniq.append(mc)
    return uniq[::-1]


def viols(path):
    v, cur, srcs = [], None, []
    for line in open(path, errors='replace'):
        m = re.match(r'\s*violation type:\s*(.+)', line)
        if m:
            cur, srcs = m.group(1).strip(), []; continue
        m = re.match(r'\s*srcs:\s*(.*)', line)
        if m:
            srcs = m.group(1).split(); continue
        m = re.search(r'bbox = \( ([\d.-]+), ([\d.-]+) \) - \( ([\d.-]+), ([\d.-]+) \) on Layer (\S+)', line)
        if m and cur:
            x1, y1, x2, y2 = map(float, m.group(1, 2, 3, 4))
            v.append({'t': cur, 'l': m.group(5), 'x': (x1 + x2) / 2, 'y': (y1 + y2) / 2, 'srcs': srcs})
    return v


def main():
    rpt, log = sys.argv[1], sys.argv[2]
    V, M = viols(rpt), macros(log)
    step = 50.0
    bins = collections.defaultdict(list)
    for i, a in enumerate(V):
        bins[(int(a['x'] // step), int(a['y'] // step))].append(i)
    # connected components of occupied bins
    comp, cid = {}, 0
    for b in bins:
        if b in comp:
            continue
        stack = [b]; comp[b] = cid
        while stack:
            cx, cy = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (cx + dx, cy + dy)
                    if nb in bins and nb not in comp:
                        comp[nb] = cid; stack.append(nb)
        cid += 1
    cl = collections.defaultdict(list)
    for b, c in comp.items():
        cl[c].extend(bins[b])
    clusters = []
    for c, idx in cl.items():
        xs = [V[i]['x'] for i in idx]; ys = [V[i]['y'] for i in idx]
        clusters.append({'count': len(idx), 'bbox_um': [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)],
                         'types': dict(collections.Counter(V[i]['t'] for i in idx).most_common(6)),
                         'layers': dict(collections.Counter(V[i]['l'] for i in idx).most_common(6))})
    clusters.sort(key=lambda c: -c['count'])
    # per macro
    per = []
    inside_any = 0
    for mc in M:
        x1, y1, x2, y2 = mc['bbox']
        idx = [i for i, a in enumerate(V) if x1 - MARGIN <= a['x'] <= x2 + MARGIN and y1 - MARGIN <= a['y'] <= y2 + MARGIN]
        inside = [i for i in idx if x1 <= V[i]['x'] <= x2 and y1 <= V[i]['y'] <= y2]
        inside_any += len(idx)
        pins = collections.Counter()
        for i in idx:
            for s in V[i]['srcs']:
                if mc['name'].split('.')[-2] in s or '/A_' in s:
                    pins[re.sub(r'\[\d+\]', '[*]', s.split('/')[-1])] += 1
        per.append({'macro': mc['name'], 'orient': mc['orient'], 'bbox_um': [round(t, 1) for t in mc['bbox']],
                    'violations_within_%dum' % MARGIN: len(idx), 'inside_outline': len(inside),
                    'types': dict(collections.Counter(V[i]['t'] for i in idx).most_common(5)),
                    'layers': dict(collections.Counter(V[i]['l'] for i in idx).most_common(5)),
                    'pins_named': dict(pins.most_common(8))})
    per.sort(key=lambda p: -p['violations_within_%dum' % MARGIN])
    src = collections.Counter()
    for a in V:
        for s in a['srcs']:
            src[re.sub(r'\d+', '#', s)] += 1
    r = {'report': rpt, 'violations': len(V), 'near_macros': inside_any, 'away_from_macros': len(V) - inside_any,
         'by_type': dict(collections.Counter(a['t'] for a in V).most_common()),
         'by_layer': dict(collections.Counter(a['l'] for a in V).most_common()),
         'by_type_layer': dict(collections.Counter(a['t'] + '/' + a['l'] for a in V).most_common(15)),
         'clusters_top': clusters[:12], 'n_clusters': len(clusters), 'per_macro': per,
         'source_patterns_top': dict(src.most_common(25))}
    s = json.dumps(r, indent=1)
    if len(sys.argv) > 3:
        open(sys.argv[3], 'w').write(s + '\n')
    print(s)


if __name__ == '__main__':
    main()
