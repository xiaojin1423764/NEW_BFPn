# FLUKA IDD curves

The curves are extracted from the homogeneous paper cases generated from
`2504.00340v1.pdf`, using the total-dose USRBIN `fort.51` output.

For each depth bin, the integrated depth dose is computed as
`IDD(x) = sum(D(x,y,z) * dy * dz)`. The source meshes have 1 x 1
transverse bins over [-4, 4] cm in each direction and 4000 depth bins
over [0, 40] cm. CSV values are per primary in the FLUKA dose units
(GeV/g); the integrated column includes the transverse area factor.
The plotted curves are normalized independently to their Bragg peak.

Files: `idd_total_curves.png`, `idd_total_curves.pdf`, and one CSV per
material/energy case.
