"""Preserve full Q1 metric operator, add FLUKA S and true PCG residual audit."""
import argparse
from pathlib import Path
import shutil
import subprocess
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    output=p.parse_args().output.resolve()
    if output.exists():p.error(f'Output exists: {output}')
    shutil.copytree(ROOT/'uv-source',output)
    subprocess.run(['patch','--batch','-p0','-i',str(ROOT/'fluka_stopping_table.patch')],cwd=output,check=True)
    subprocess.run(['patch','--batch','-p1','-i',str(ROOT/'pcg_residual_audit.patch')],cwd=output,check=True)
    angle=output/'src/angle_diffusion.cu'
    s=angle.read_text();old='constexpr double kBreakdownTolerance = 1.0e-30;'
    assert s.count(old)==1
    angle.write_text(s.replace(old,'constexpr double kBreakdownTolerance = 0.0;'))
    print(output)
