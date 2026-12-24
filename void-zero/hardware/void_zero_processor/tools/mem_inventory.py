"""Memory inventory from a Yosys JSON written after `memory -nomap` (tools/synth_ihp.sh inv): every memory array
with depth / width / ports, and the flip-flop bits outside them. usage: mem_inventory.py <json> <top module>"""
import json,sys
d=json.load(open(sys.argv[1])); m=d['modules'][sys.argv[2]]
g=lambda v:int(v,2) if set(v)<=set('01') else int(v)
tot=0; ff=0; rows=[]
for n,c in m['cells'].items():
    t=c['type']; p=c['parameters']
    if t=='$mem_v2':
        b=g(p['SIZE'])*g(p['WIDTH']); tot+=b
        rows.append((n.split('$')[0].split('\\')[-1][:70] or n[:70], g(p['SIZE']), g(p['WIDTH']), g(p['RD_PORTS']), g(p['WR_PORTS']), b))
    elif 'dff' in t.lower() or 'dlatch' in t.lower():
        ff+=g(p['WIDTH'])
for r in sorted(rows,key=lambda r:-r[5]): print("MEM %-70s depth=%d width=%d rd=%d wr=%d bits=%d"%r)
print('memory bits',tot,'other ff bits',ff,'sum',tot+ff)
