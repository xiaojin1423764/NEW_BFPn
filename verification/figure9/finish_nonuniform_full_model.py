"""Monitor the authorized long full-model run; finalize artifacts after completion."""
import json,subprocess,time
from run_nonuniform_full_model import OUT,run
from run_low_energy_stopping_audit import ROOT,write


def main():
    target=OUT/'n41_alpha3'
    while not json.loads((target/'status.json').read_text()).get('complete'):
        text=(target/'dose_components_audit.csv').read_text() if (target/'dose_components_audit.csv').exists() else ''
        lines=[line for line in text.splitlines()[1:] if len(line.split(','))==8]
        depth=float(lines[-1].split(',')[0]) if lines else 0.
        write(OUT/'progress.json',{'complete':False,'last_flushed_depth_cm':depth,'percent':100*depth/40})
        print(f'Last flushed depth {depth:.2f}/40 cm ({100*depth/40:.1f}%)',flush=True)
        time.sleep(50)
    run(OUT/'build/bfp_full_metric_solver',11,0.,10)
    for script in ('verify_nonuniform_full_source.py','analyze_nonuniform_full_model.py'):
        subprocess.run([str(ROOT/'venv/bin/python'),str(ROOT/script)],check=True)
    write(OUT/'progress.json',{'complete':True,'last_flushed_depth_cm':40.,'percent':100.})

if __name__=='__main__':main()
