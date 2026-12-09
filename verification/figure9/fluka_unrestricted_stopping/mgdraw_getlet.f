      SUBROUTINE MGDRAW ( ICODE, MREG )
      INCLUDE 'dblprc.inc'
      INCLUDE 'dimpar.inc'
      INCLUDE 'caslim.inc'
*
*     Export FLUKA's unrestricted proton LET for the PBONE material.
*     GETLET returns keV/(um * g/cm3); 10*rho converts to MeV/cm.
*     Material index 28 is checked against the run's .out file.
*
      INTEGER ICODE, MREG, NEWREG, IP
      DOUBLE PRECISION XSCO, YSCO, ZSCO, RULL
      DOUBLE PRECISION EMEV, EKIN, PLA, LET, STOPPING
      DOUBLE PRECISION GETLET
      LOGICAL DONE
      SAVE DONE
      DATA DONE /.FALSE./

      RETURN

      ENTRY BXDRAW ( ICODE, MREG, NEWREG, XSCO, YSCO, ZSCO )
      RETURN

      ENTRY EEDRAW ( ICODE )
      IF (.NOT. DONE) THEN
         OPEN (UNIT=67, FILE='PBONE_GETLET.csv', STATUS='UNKNOWN',
     &         FORM='FORMATTED')
         WRITE (67,'(A)') 'energy_MeV,stopping_MeV_per_cm,' //
     &         'unrestricted_LET_keV_per_um_per_g_cm3'
         DO IP = 0, 1000
            EMEV = 1.0D0 + 259.0D0 * DBLE(IP) / 1000.0D0
            EKIN = EMEV / 1000.0D0
            PLA = SQRT(EKIN * (EKIN + 2.0D0 * 0.9382720813D0))
            LET = GETLET(1, EKIN, PLA, 0.0D0, 28)
            STOPPING = LET * 10.0D0 * 1.757D0
            WRITE (67,'(ES20.12,A,ES20.12,A,ES20.12)')
     &            EMEV, ',', STOPPING, ',', LET
         END DO
         CLOSE (67)
         DONE = .TRUE.
      END IF
      RETURN

      ENTRY ENDRAW ( ICODE, MREG, RULL, XSCO, YSCO, ZSCO )
      RETURN

      ENTRY SODRAW
      RETURN

      ENTRY USDRAW ( ICODE, MREG, XSCO, YSCO, ZSCO )
      RETURN
      END
