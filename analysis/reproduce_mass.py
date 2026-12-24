"""Reproduce the reported physical-property diagnostics WITHOUT MPI or training."""
import csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'code/fractional_revision'))
from audit_results import density

def write(name,rows):
    with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    candidates=json.loads((ROOT/'selected_candidates.json').read_text())
    reference={(int(r['case']),int(r['seed'])):r for r in csv.DictReader((ROOT/'mass_diagnostics.csv').open())}
    rows=[];curves=[]
    for r in candidates:
        c,s=int(r['case']),int(r['seed'])
        d=density(c,r['expression'],0.9)
        assert d is not None, (c,s)
        row=dict(case=c,seed=s,run_id=r['run_id'],minimum=d['minimum'],
                 negative_fraction=d['negative_fraction'],mass_initial=d['mass'][0],
                 mass_final=d['mass'][-1],reference_mass_initial=d['reference_mass'][0],
                 reference_mass_final=d['reference_mass'][-1],mass_mae=d['mass_mae'])
        for key in ('minimum','negative_fraction','mass_initial','mass_final','reference_mass_initial','reference_mass_final','mass_mae'):
            if not np.isclose(row[key],float(reference[c,s][key]),rtol=1e-8,atol=1e-12):
                raise ValueError(f"{c}, {s}, {key}: {row[key]} != {reference[c,s][key]}")
        rows.append(row)
        for t,m,ref in zip(d['time'],d['mass'],d['reference_mass']):
            curves.append(dict(case=c,seed=s,time=t,mass=m,reference_mass=ref,absolute_error=abs(m-ref)))
    write('mass_diagnostics_recomputed.csv',rows)
    write('mass_trajectories_recomputed.csv',curves)
    print(f"PASS: {len(rows)} selected expressions, {len(curves)} time samples; all diagnostics match archived audit.")

if __name__=='__main__':main()
