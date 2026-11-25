# Independent Scale-Aware solver

Derived from HOLYNOTBAD/ISB-NMPC commit `77d0d8f70cfd1f167f607c6fbbb4ef08e725b534`.
Original files and their licenses remain under `third_party/isb_nmpc/` unchanged.
The local model and native bridge are GPL-3.0-only, consistent with upstream.

ACADO code generation uses commit `b8e586639fc714bf3263152637da3b0efce23a32`.
Generated source retains its ACADO copyright notices. The ACADO LGPL license
is included as `scale_aware_codegen/ACADO-LICENSE.txt`; the accompanying GPL
license is present as `third_party/isb_nmpc/LICENSE`. qpOASES is reused from
the pinned upstream tree with its original license and attribution.

Changes: auxiliary accumulator states are instantaneous nonnegative slack;
last controls are slack rates; stage and terminal box FOV are soft constrained;
terminal residuals expand from 3 to 5; online data expand from 26 to 29.
The first 16 state derivatives and first five controls retain upstream dynamics.
The generated files are separate and never replace the official solver.

Regeneration instructions and validation are in
`docs/Scale-Aware-ISB-NMPC接入说明.md` and `scripts/generate_scale_solver.py`.
