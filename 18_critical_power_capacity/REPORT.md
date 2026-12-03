# Research 18 interim report

Status: INCOMPLETE, mathematical core checkpoint. Existing research folders and M3 costs have not been changed.

PR29 reported no incremental capacity prediction benefit (test 7,143 strokes, natural NLL 0.39023528). PR31 reported a small and statistically uncertain improvement against natural termination on 802 test rallies (natural winner Brier 0.249525, CRPS 3.8845; selected braking/direction model 0.249463, 3.8783). PR32 reported replacement model NLL 0.6551650 versus natural 0.3902353 on 7,143 strokes; no incremental evidence. These are historical PR-reported scores, NOT results for research18, and denominators differ.

11 local core tests passed. Repository connector access succeeded, direct git/network access in local compute failed. No actual fitting or final comparison has been performed. No Bellman calculation is justified at this stage. See RESUME.md, MODEL_DEFINITION.md, and REQUEST.md.

## Remote checkpoint 2026-12-03

Stage1.py and .github/workflows/research18-stage1.yml published. Workflow [47060895022](https://github.com/lollipop190000/badminton_algorithm/actions/runs/47060895022) at commit da4d02cd5f9a8c2bff35133e20f9c6d699636a10; job 144095816168. Verified: setup, install, core tests and pinned input download steps success; preliminary stroke optimization in progress. No artifact available/verified yet; do not launch duplicate. Full input hash validation occurs inside stage1 before scoring; download-step success alone does not establish hash equality. Draft PR #33 is open. Once run ends, inspect logs and checkpoint artifact before retrying. See FITTING_METHOD.md. Stage2 and all final evaluation remain unfinished.
