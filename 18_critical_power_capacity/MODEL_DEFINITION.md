# Model definition (core checkpoint)

The full protocol is REQUEST.md. All quantities are M3-derived proxies. No physiology measurement is claimed.

E'=E exp(-c/E0); M=S0 E/E0. P=c/t, D=max(c-Pc*t,0).
For P>=Pc, unconstrained S'=-(P-Pc). To account for the moving upper cap throughout the interval, the projected solution is max(0,min(S_initial-d*t, min_{0<=u<=t}(M_initial exp(-P*u/E0)-d*(t-u)))). The interior minimizer is log((P/E0)*M_initial/d)/(P/E0) when it lies in the interval. At P=Pc use min(S,M_end).
For P<Pc, the midpoint exponential integrator updates against the cap at the midpoint and projects to the cap at the end of each substep. This is a numerical method, not an exact varying-cap solution. Fixed-cap recovery is exact; one varying-cap convergence test is included. Broader convergence checks on real candidates remain required.

Probability vector order is L,W,Q_1,... . Logistic intercepts are solved by bisection on training visits, preserving mean L and mean W, including structural zero and one cases. Additional transfers infeasible Q mass to W. Calibrated uses latent b=q0/mean_r and rejects negative residual mass or positive q0 with zero mean_r. A successful physical transition must sample from the same donor law conditioned on feasibility. S=0 alone is never a terminal event.

Frozen cost-table contract: r=1 current hitter A; r=0 current hitter B. Table is two parity x 4096 histories x 8 actions x 16 receiving zones x two fixed players. Use C_total_J_per_kg without adding another swing. The first 3 strokes have no complete history; use archived event-level M3 plus existing swing once, flag this prefix proxy. Source PR29 data_audit.py and topic10 adapter.py. Existing kernel stores L/W/C, conditional receive, empirical action policy; convert C*K to Q. Baseline state i is history plus current action for conditional stroke prediction. All model comparisons must share the action policy.

No integration or real-data fit has been verified yet.
