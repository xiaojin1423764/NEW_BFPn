"""Create an isolated finite-width incident-angle diagnostic source copy."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--sigma', type=float, choices=(0.1, 0.3), default=0.3)
args = parser.parse_args()
source = ROOT / 'uv-source'
destination = Path('/tmp/new-bfpn-delta-smooth-source' if args.sigma == 0.3
                   else '/tmp/new-bfpn-delta-smooth01-source')
if destination.exists():
    raise SystemExit(f'Refusing to overwrite {destination}')
shutil.copytree(source, destination)
main = destination / 'src/main.cu'
text = main.read_text()
original = 'phys.a_2 = 1.0 / 2.0 / 1e-6 / 1e-6;'
sigma = f'{args.sigma:g}'
replacement = f'phys.a_2 = 1.0 / 2.0 / {sigma} / {sigma};'
if text.count(original) != 1:
    raise RuntimeError('Expected angular-width assignment exactly once')
main.write_text(text.replace(original, replacement))
print(destination)
