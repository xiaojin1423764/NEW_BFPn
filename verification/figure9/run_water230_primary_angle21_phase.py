"""Water230 11→21 angle-only control through 20 cm with identical primary coefficients."""
import json
import os

import numpy as np

from audit_cuboid_primary_crossings import call, read
from run_cuboid_primary_phase_audit import WORK


def main():
    ref=WORK/'water230/gpu'
    assert (ref/'complete').exists()
    out=WORK/'water230/gpu-angle21';out.mkdir(exist_ok=False)
    cfg=json.loads((ref/'run_manifest.json').read_text());cmd=cfg['command'];opts=cfg['environment']
    for k,v in [('--nmu','21'),('--nom','21'),('--time','20'),('--output-dir',str(out))]:
        cmd[cmd.index(k)+1]=v
    for k in ('BFPN_DUMP_PRIMARY_PHASE','BFPN_NUMBER_AUDIT'):opts[k]='300 1000'
    assert '--eq15-straggling' in cmd and '--straggling-table' not in cmd
    assert not opts.get('BFPN_PRIMARY_ELASTIC_JUMP')
    (out/'run_manifest.json').write_text(json.dumps(cfg,indent=2)+'\n')
    e={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')};e.update(opts)
    call(['stdbuf','-oL',*cmd],out,'run',e)
    for name in ('stopping_faces_audit.csv','straggling_audit.csv','sigma101_coefficients.csv'):
        assert (out/name).read_bytes()==(ref/name).read_bytes(),name
    c=read(out/'cn_number_ledger.csv');t=read(out/'transport_number_ledger.csv')
    assert len(c)==2000 and len(t)==1000
    np.testing.assert_allclose(c['number_new'][::2],t['before'],atol=4e-13,rtol=0)
    np.testing.assert_allclose(c['number_old'][1::2],t['after_transverse2'],atol=4e-13,rtol=0)
    (out/'complete').touch()
    print(out,flush=True)


if __name__=='__main__':main()
