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
    drc = [l for l in log if l.startswith('DRC violations')]
    if drc: r['drc'] = drc[-1]
    r['power_grid'] = [l for l in log if 'PSM-0040' in l or 'not connected' in l.lower()][:6]
    s = json.dumps(r, indent=1)
    if len(sys.argv) > 3:
        open(sys.argv[3], 'w').write(s + '\n')
    print(s)


if __name__ == '__main__':
    main()
