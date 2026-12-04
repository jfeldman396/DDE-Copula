OVERLEAF REPLACEMENT FIGURES - December 4, 2026

All 1,800 corrected shared-engine RL fits completed successfully: 100
replications per J=50/100/150 and n=500/1000/2000/4000/8000/16000.
Includes three validated pilots of this exact corrected method. No older
RL fits enter this packet. Execution completion does not certify global
optimality or posterior mixing.

Upload the folders matching your existing Overleaf paths and replace files:
  main_comparison_figures/J{50,100,150}_B{1,2}_main_MSE.pdf
  updated_heatmaps/J{50,100,150}_B{1,2}_est_updated.pdf
This GitHub directory contains the 12 canonical PDF files. The separately
delivered Overleaf ZIP also supplies PNGs and identical-content filename
aliases used by earlier paper versions.

Six main-paper MSE plots and six supplement heatmaps are included.
The MSE plots show all six sample sizes; heatmaps retain n=1000/4000/16000
and Truth, with MAP, truncated-lasso RL and Poisson DDE rows.
The DDE and Poisson reference summaries are numerically unchanged.

SCORING AND SELECTION
Native 15/5 scoring includes intercepts: B1 denominator J*16; B2 denominator
15*6=90. No broader padded denominator is used. Label alignment and the
mean-zero/variance-one Z normalization are preserved.
MAP uses the original correct-dimension eligibility rule; RL and Poisson
have no dimension exclusion. Each method/J/n/layer independently excludes
MSE above Q3+1.5*(Q3-Q1). The retained IDs are identical between that
method/setting/layer's MSE mean and heatmap. MSE_SUMMARY.csv reports all
retained counts; ELIGIBILITY_AND_EXCLUSIONS.json preserves exclusions.
Untrimmed errors are included for transparency, especially for J50 RL.
Heatmaps use symmetric truth-based color limits with saturation indicated.

This final packet supersedes earlier RL replacement packets and preliminary
plots. Historical files and manuscript originals were not modified.

The full untrimmed replicate table is losslessly compressed as .csv.gz.
AVERAGE_WEIGHT_MATRICES.npz preserves the plotted heatmap matrices.
The implementation is commit 9f51cf69b7f7474609d604d95e32291a286f18de.
