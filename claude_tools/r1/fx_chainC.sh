#!/bin/bash
# Wave 4, lane C (11-15): keep distilling the r0 nets and the r1 nets (kd 1000, lr 4e-4, warm restarts of 8 epochs), twin one step ahead for r0.
cd /workspace/cx
I_P0=runs_x/PW5CT4F_s96_r0e.pt ./fx_prodk3.sh 1000 f 8.0 0.0004 "p0"
./fx_twc.sh SPC4_r0_s1000e24c runs_x/SPC4_r0_s1000e16c.pt 0 rg80 ct4 8.0 0.0004 --mirror ""
I_P0=runs_x/PW5CT4F_s96_r0f.pt ./fx_prodk3.sh 1000 g 8.0 0.0004 "p0"
I_MG15=runs/MA15CT4F_s96_r0s_last.pt I_MG25=runs/MA25CT4F_s197_r0s_last.pt ./fx_prodmg3.sh 1000 t 8 0.0004
I_M1=runs_x/PW5CT4MF_s96_r1s.pt I_U1=runs_x/PW5CT6F_s300_r1s.pt ./fx_prodk3.sh 1000 t 4.0 0.0004 "m1 u1"
I_P0=runs_x/PW5CT4F_s96_r0g.pt ./fx_prodk3.sh 1000 h 8.0 0.0004 "p0"
echo "CHAINC_DONE $(date -u +%T)" >> logs/fx_chain.log
