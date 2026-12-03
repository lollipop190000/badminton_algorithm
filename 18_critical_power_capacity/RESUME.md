# Research 18 checkpoint (INCOMPLETE)

Base main: fc71bc99aaf52489ee43b2271128c23f0734fcb1.
Read-only dependencies: PR29 b92d041a0809e6608c83b6a4ba76036d32759604; PR31 0c71ffb87ba30031c8bbd5474b4c0206341f3ff5; PR32 70c3b7ee1f4c89f8c6d2be1b3867f4aa77015d85.
PR32 depends on PR29. Main does not contain the topic16 stroke ledger. Pin dependencies explicitly rather than merging or modifying earlier work.

Completed: request, numerical core, 11 core unit tests in isolated local Python; remote core and test blob SHA match local. No real-data candidate evaluated. Local network DNS lookup for github.com failed, and pyarrow is not installed. The connected GitHub app reads/writes repository files but is not a Python runner.

Next: real-data input audit, exact M3 tensor loading, prefix replay, empirical time routing, baseline calibration, actual objective optimization, frozen validation/test, paired bootstrap, ablations and plots. Bellman is gated on evidence. No final parameter or superiority claim.

Existing M3 file must retain SHA256 0f82a7016bace6703007ac7011c4383db4837264f026f9bec8b4cc4083dd2dad. Verify actual file bytes before use. PR29 archived stroke ledger SHA256 31eb959ffd4e6bbae0cb79873e91bb628d4b995c12e189b2508388fb44284477. Archived natural kernel SHA256 4e1a39a9bc57b05b3353df96e6495c3f27b2f8947837de344a29a129e491. These are upstream-reported hashes, not newly computed here.

Run core tests: cd 18_critical_power_capacity && python -m unittest -v test_core.
No full fit results exist yet. Never substitute historical scores for topic18 metrics.

## Remote checkpoint 2026-12-03

Stage1.py and .github/workflows/research18-stage1.yml published. Workflow [47060895022](https://github.com/lollipop190000/badminton_algorithm/actions/runs/47060895022) at commit da4d02cd5f9a8c2bff35133e20f9c6d699636a10; job 144095816168. Verified: setup, install, core tests and pinned input download steps success; preliminary stroke optimization in progress. No artifact available/verified yet; do not launch duplicate. Full input hash validation occurs inside stage1 before scoring; download-step success alone does not establish hash equality. Draft PR #33 is open. Once run ends, inspect logs and checkpoint artifact before retrying. See FITTING_METHOD.md. Stage2 and all final evaluation remain unfinished.
