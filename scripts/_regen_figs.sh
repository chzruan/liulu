#!/bin/bash
# Regenerate all report figures with current code, copy into docs/figs.
cd /cosma8/data/dp203/dc-ruan1/liulu || exit 1
mc="micromamba run -n cosemu python"
L=/tmp/regen; mkdir -p $L

# independent figures -> parallel
$mc scripts/empirical_pdf_test.py            > $L/emp.log  2>&1 &
$mc scripts/pdf_bakeoff.py                   > $L/bake.log 2>&1 &
$mc scripts/nig_streaming_test.py            > $L/nig.log  2>&1 &
$mc scripts/plot_pdf_comparison.py           > $L/fid.log  2>&1 &
$mc scripts/plot_pdf_massbins.py --gravity LCDM > $L/mbL.log 2>&1 &
$mc scripts/plot_pdf_massbins.py --gravity fRn1 > $L/mbF.log 2>&1 &
$mc scripts/plot_lambda_improvement.py       > $L/li.log   2>&1 &
$mc scripts/plot_lambda_xi2_calibration.py   > $L/lx.log   2>&1 &
wait

# streaming_vs_halos: shared output filename -> sequential, copy between
$mc scripts/test_streaming_vs_halos.py --boxes 1-10  --logM_min 13.0 \
    --outdir data/measurements/halos_LCDM_imodel0 > $L/s10.log 2>&1
cp plots/streaming_vs_halos_M13p0.pdf plots/streaming_vs_halos.pdf
$mc scripts/test_streaming_vs_halos.py --boxes 1-100 --logM_min 13.0 \
    --outdir data/measurements/halos_LCDM_imodel0 > $L/s100.log 2>&1
cp plots/streaming_vs_halos_M13p0.pdf plots/streaming_vs_halos_100box.pdf

# AbacusSummit cross-validation (fine grid) + the Abacus-vs-DEGRACE FoG figure
# (fog figure needs the halos_LCDM_imodel0 aggregates -> after the 100-box run)
$mc scripts/streaming_vs_abacus.py        > $L/abacus.log 2>&1
$mc scripts/plot_abacus_vs_degrace_fog.py > $L/fog.log    2>&1

# copy everything the report references into docs/figs
for f in empirical_pdf_test pdf_bakeoff nig_vs_skewt_xi2 pdf_comparison_fiducial \
         pdf_comparison_massbins_LCDM pdf_comparison_massbins_fRn1 lambda_improvement \
         lambda_xi2_calibration streaming_vs_halos streaming_vs_halos_100box \
         streaming_vs_abacus abacus_vs_degrace_fog; do
  cp plots/$f.pdf docs/figs/ 2>/dev/null && echo "copied $f" || echo "MISSING $f"
done
echo "REGEN_DONE"