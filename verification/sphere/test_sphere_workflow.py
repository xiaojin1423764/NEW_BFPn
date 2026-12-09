"""End-to-end scoring regressions, including empty terminal sphere slices."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from run_sphere import remap
from spherical_geometry import SphereGeometry


class ScoringWorkflowTests(unittest.TestCase):
    def setup_files(self, root):
        # A finite first plane and an empty terminal plane. The terminal plane
        # has no spatial CSV rows, but remains present in the original IDD.
        (root/'sphere_dose_planes.csv').write_text(
            's_cm,y_cm,z_cm,primary_area_dose,total_area_dose\n'
            '2,0,-0.5,1,1.5\n2,0,0.5,2,2.5\n')
        np.savetxt(root/'idd_output.txt',[[2,3],[4,0]],header='x_cm value')
        np.savetxt(root/'idd_total_output.txt',[[2,4],[4,0]],header='x_cm value')

    def test_empty_terminal_plane_and_repeatable_remapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.setup_files(root)
            g=SphereGeometry(radius=2,source_angle_deg=0)
            result=remap(root,g,2,2,1)
            self.assertAlmostEqual(result['primary_integral'],6)
            self.assertAlmostEqual(result['total_integral'],8)
            np.testing.assert_allclose(result['ab_conservation_absolute_error'],0,atol=1e-14)
            beam=np.loadtxt(root/'idd_beam.csv',delimiter=',')
            np.testing.assert_allclose(beam,[[2,3,4],[4,0,0]])
            ab=(root/'idd_output.txt').read_bytes()
            remap(root,g,2,2,1)
            self.assertEqual(ab,(root/'idd_output.txt').read_bytes())
            self.assertTrue((root/'beam_idd_output.txt').exists())

    def test_wrong_original_integral_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.setup_files(root)
            np.savetxt(root/'idd_output.txt',[[2,30],[4,0]])
            with self.assertRaisesRegex(ValueError,'Plane integral'):
                remap(root,SphereGeometry(radius=2,source_angle_deg=0),2,2,1)

if __name__=='__main__':unittest.main()
