#!/usr/bin/env python3
"""Summarise one VZP-1 OpenROAD run directory (vzp1_pnr2.tcl): per-layer global-routing overflow (GRT final
congestion report in the log), overflow per 400 um region (congestion.rpt), timing (<stage>.tns.rpt), area / utilisation
(report_design_area lines), DRC count. Usage: vzp1_route_summary.py <run dir> <log file> [out.json]"""
import json, re, sys, os, collections


def layers(log):
    out, on = {}, False
    for line in log:
        if 'Final congestion report' in line:
            out, on = {}, True          # keep the last report
            continue
        if on:
            m = re.match(r'\s*(Metal\d|TopMetal\d|Total)\s+(\d+)\s+(\d+)\s+([\d.]+)%\s+(\d+)\s*/\s*(\d+)\s*/\s*(\d+)', line)
            if m:
                n = m.group(1)
                out[n] = {'resource': int(m.group(2)), 'demand': int(m.group(3)), 'usage_pct': float(m.group(4)),
                          'max_h': int(m.group(5)), 'max_v': int(m.group(6)), 'overflow': int(m.group(7))}
                if n == 'Total':
                    on = False
    return out


def regions(path, step=400.0):
    if not os.path.exists(path):
        return None
    tot = h = v = n = 0
    cur = None
    grid = collections.Counter()
    for line in open(path):
        if line.startswith('violation type'):
            cur = 'H' if 'Horiz' in line else 'V'
        m = re.search(r'overflow:(\d+)', line)
        if m:
            o = int(m.group(1)); tot += o; n += 1
            if cur == 'H': h += o
            else: v += o
            last = o
        m = re.search(r'bbox = \( ([\d.]+), ([\d.]+) \)', line)
        if m:
            grid['%d,%d' % (int(float(m.group(1)) // step), int(float(m.group(2)) // step))] += last
    return {'overflow_gcells': n, 'overflow_total': tot, 'overflow_h': h, 'overflow_v': v,
            'region_step_um': step, 'overflow_by_region_xy': dict(sorted(grid.items()))}


def timing(path):
    if not os.path.exists(path):
        return None
    t = open(path).read()
    g = lambda k: (float(re.search(k + r'\s+(-?[\d.e+-]+)', t).group(1)) if re.search(k + r'\s+(-?[\d.e+-]+)', t) else None)
    ws = re.findall(r'worst slack\s+(-?[\d.e+-]+)', t)
    return {'tns_ns': g('tns'), 'wns_ns': g('wns'), 'worst_setup_ns': float(ws[0]) if ws else None,
            'worst_hold_ns': float(ws[1]) if len(ws) > 1 else None,
            'setup_violating_endpoints': g('setup_violating_endpoints'),
            'hold_violating_endpoints': g('hold_violating_endpoints')}


def drc(path, step=400.0):
    """TritonRoute DRC report (detailed_route -output_drc): counts by type, by layer, by 400 um region."""
    if not os.path.exists(path):
        return None
    by_t, by_l, by_r = collections.Counter(), collections.Counter(), collections.Counter()
    n, cur = 0, None
    for line in open(path, errors='replace'):
        m = re.match(r'\s*violation type:\s*(.+)', line)
        if m:
            cur = m.group(1).strip(); continue
        m = re.search(r'bbox = \( ([\d.-]+), ([\d.-]+) \) - \( ([\d.-]+), ([\d.-]+) \) on Layer (\S+)', line)
        if m and cur:
            n += 1; by_t[cur] += 1; by_l[m.group(5)] += 1
            by_r['%d,%d' % (int(float(m.group(1)) // step), int(float(m.group(2)) // step))] += 1
    return {'violations': n, 'by_type': dict(by_t.most_common()), 'by_layer': dict(by_l.most_common()),
            'region_step_um': step, 'by_region_xy': dict(sorted(by_r.items()))}


def drt_iters(log):
    """violations reported after each TritonRoute iteration"""
    out = []
    for i, line in enumerate(log):
        m = re.search(r'Number of violations = (\d+)', line)
        if m: out.append(int(m.group(1)))
    return out


def main():
    d, logf = sys.argv[1], sys.argv[2]
    log = open(logf, errors='replace').read().splitlines()
    r = {'run': os.path.basename(os.path.abspath(d))}
    for line in log:
        if line.startswith('VZP1PNR2 '):
            r['config'] = dict(kv.split('=', 1) for kv in line.split()[1:])
    areas = [l for l in log if l.startswith('Design area')]
    if areas:
        m = re.match(r'Design area (\d+) u\^2 (\d+)% utilization', areas[-1])
        if m: r['design_area_um2'] = int(m.group(1)); r['utilisation_pct'] = int(m.group(2))
    r['grt_layers'] = layers(log)
    r['grt_regions'] = regions(os.path.join(d, 'congestion.rpt'))
    for st in ('place', 'screen', 'cts', 'grt', 'route'):
        t = timing(os.path.join(d, st + '.tns.rpt'))
        if t: r['timing_' + st] = t
    unrouted = sum(1 for l in log if 'GRT-0026' in l)
    r['grt_missing_route_warnings'] = unrouted
    dl = [l for l in log if l.startswith('DRC violations')]
    if dl: r['drc'] = dl[-1]
    r['drt_violations_per_iteration'] = drt_iters(log)
    r['drt_report'] = drc(os.path.join(d, 'drt.drc.rpt'))
    r['power_grid'] = [l for l in log if 'PSM-0040' in l or 'not connected' in l.lower()][:6]
    s = json.dumps(r, indent=1)
    if len(sys.argv) > 3:
        open(sys.argv[3], 'w').write(s + '\n')
    print(s)


if __name__ == '__main__':
    main()
