"""Prepare the opt-in weak source candidate from the frozen instrumented solver."""
import argparse
from pathlib import Path
import shutil
import subprocess
ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=ROOT/'weak-source')
dest=parser.parse_args().output.resolve()
if dest.exists():raise SystemExit(f'Refusing to overwrite {dest}')
shutil.copytree(ROOT/'paper-source',dest)
native=ROOT.parents[1]/'docs/projected_boltzmann/solver/cuda'
driver=dest/'apply_weak_source.cmake'
driver.write_text(f'''set(GENERATED_PROJECT "{dest}")
set(bfp "${{GENERATED_PROJECT}}/src/bfpm_solver.cu")
file(READ "${{bfp}}" bfp_text)
include("{native}/patch_weak_source.cmake")
file(WRITE "${{bfp}}" "${{bfp_text}}")
''')
subprocess.run(['cmake','-P',str(driver)],check=True)
print(dest)
