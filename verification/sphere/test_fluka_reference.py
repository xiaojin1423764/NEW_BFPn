"""Independent checks of FLUKA input coordinates and dose-unit conversion."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from fluka_reference import make_input, parse_lis
from spherical_geometry import SphereGeometry


class FlukaReferenceTests(unittest.TestCase):
    def test_bone_material_and_source(self):
        text,beam=make_input(SphereGeometry(radius=20,tilt_deg=-5),230,1,50000,1231811,2000,
                             sigma_yz=.3,material='bone')
        self.assertIn('MATERIAL,0,0,1.757,0,0,0,PBONE',text)
        self.assertIn('ASSIGNMAT,PBONE,regTarg',text)
        self.assertNotIn('PWATER',text)
        self.assertEqual(sum(line.endswith(',PBONE') and line.startswith('COMPOUND')
                             for line in text.splitlines()),3)
        self.assertIn('AUXSCORE,USRBIN,BEAMPART,0,DosePrim,DosePrim',text)
        self.assertEqual(beam['energy_MeV'],230)

    def test_rotated_gaussian_and_vacuum_entrance(self):
        for tilt in (0,-5,5):
            geometry=SphereGeometry(radius=20,tilt_deg=tilt)
            text,beam=make_input(geometry,100,1,50000,1231811,2000,sigma_yz=.3)
            cards={line.split(',')[0]:line.split(',')[1:] for line in text.splitlines() if ',' in line}
            np.testing.assert_allclose(np.array(cards['BEAM'][3:5],float),-2*np.sqrt(2*np.log(2))*.3)
            frame=np.array(cards['BEAMAXES'],float).reshape(2,3)
            np.testing.assert_allclose(frame@frame.T,np.eye(2),atol=1e-15)
            np.testing.assert_allclose(frame[1][[2,0,1]],geometry.direction)
            np.testing.assert_allclose(frame[0][[2,0,1]],geometry.rotation[:,1])
            np.testing.assert_allclose(np.array(cards['BEAMPOS'][3:5],float),0)
            self.assertIn('ASSIGNMAT,VACUUM,regVac',text)
            self.assertIn('regBH     5 -world',text)
            self.assertEqual(beam['sigma_yz_cm'],.3)
            self.assertLess(beam['source_inset_cm'],0)

    def test_beam_coordinates_and_sphere_boundary(self):
        for tilt in (0,-5):
            geometry=SphereGeometry(radius=20,tilt_deg=tilt)
            text,beam=make_input(geometry,100,1,50000,1231811,2000)
            # Invert the coordinate permutation independently.
            source=np.asarray(beam['fluka_source_cm'])[[2,0,1]]
            direction=np.asarray(beam['fluka_direction'])[[2,0,1]]
            np.testing.assert_allclose(source,geometry.source+1e-6*geometry.direction)
            np.testing.assert_allclose(direction,geometry.direction)
            self.assertLess(np.linalg.norm(source),20)
            self.assertIn('SPH target 0 0 0 20',text)
            self.assertIn('USRBIN,-20,-20,-20,1,1,2000,&',text)
            self.assertAlmostEqual(beam['momentum_FWHM_GeV_c'],.005499404174618356)

    def test_whole_box_normalization_and_depth_origin(self):
        text='''X coordinate: from -2.0000E+01 to 2.0000E+01 cm, 1 bins
Y coordinate: from -2.0000E+01 to 2.0000E+01 cm, 1 bins
Z coordinate: from -2.0000E+01 to 2.0000E+01 cm, 2 bins
Data follow in a matrix
1.0000E-06 2.0000E-06
Percentage errors follow in a matrix
1.0000E+01 2.0000E+01
'''
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'dose.lis';path.write_text(text)
            data=parse_lis(path,20)
        np.testing.assert_allclose(data,[[10,1.6,10],[30,3.2,20]])

if __name__=='__main__':unittest.main()
