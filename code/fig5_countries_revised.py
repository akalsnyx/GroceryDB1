"""Figure 5 (revised): country differences from Türkiye, numbers from Colab output
(standardisation_scenarios.csv and country_main_revised.csv)."""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
out = sys.argv[1]
scen = {  # 6P A,B,D,E; 6P-H A,B,D,E; mixed 6P/7P A,B,D,E
 "Germany": [0.001,-0.012,-0.012,-0.016,-0.001,-0.013,-0.013,-0.018,0.000,-0.009,-0.010,-0.015],
 "France": [0.028,0.006,-0.004,-0.013,0.025,0.005,-0.006,-0.015,0.025,0.006,-0.003,-0.013],
 "Spain": [-0.002,-0.010,-0.012,-0.019,-0.004,-0.010,-0.013,-0.020,-0.008,-0.016,-0.018,-0.024],
 "Italy": [0.013,-0.012,-0.015,-0.029,0.010,-0.014,-0.017,-0.032,0.007,-0.016,-0.019,-0.032],
 "United Kingdom": [0.018,-0.006,-0.010,-0.015,0.013,-0.010,-0.016,-0.021,0.023,-0.001,-0.004,-0.011],
 "United States": [0.067,0.075,0.065,0.057,0.054,0.061,0.049,0.044,0.059,0.065,0.056,0.047]}
main = {"Germany": (-0.013,-0.022,-0.003), "France": (0.005,-0.007,0.016), "Spain": (-0.010,-0.021,0.001),
        "Italy": (-0.014,-0.024,-0.003), "United Kingdom": (-0.010,-0.021,0.001), "United States": (0.061,0.050,0.072)}
order = sorted(main, key=lambda c: main[c][0])
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(5.2, 3.0))
ax.axvspan(-0.03, 0.03, color="#eef0f3", zorder=0); ax.axvline(0, color="#555", lw=0.8)
for i, c in enumerate(order):
    v = np.array(scen[c]); ax.hlines(i, v.min(), v.max(), color="#b8bfc9", lw=6, zorder=1, capstyle="round")
    ax.scatter(v, [i]*len(v), s=9, facecolor="white", edgecolor="#7d8794", lw=0.7, zorder=2)
    m, lo, hi = main[c]; ax.hlines(i, lo, hi, color="#1f5fbf", lw=1.6, zorder=3); ax.scatter([m], [i], s=28, color="#1f5fbf", zorder=4)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
ax.set_xlabel("Difference in standardised mean FPro from Türkiye")
ax.text(0, len(order)-0.35, "Türkiye", ha="center", va="bottom", fontsize=7, color="#555")
ax.text(-0.029, -0.75, "±0.03", fontsize=6.5, color="#7d8794")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.set_ylim(-0.9, len(order)-0.2)
h = [Line2D([], [], color="#1f5fbf", marker="o", lw=1.6, ms=4, label="Main analysis: harmonised 6P, no unclassified stratum (95% cluster bootstrap)"),
     Line2D([], [], color="#7d8794", marker="o", mfc="white", lw=0, ms=3.5, label="All 12 combinations of score version and standardisation scenario")]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, -0.2), frameon=False, fontsize=6.8)
fig.tight_layout()
for e in ["png", "tiff", "pdf"]: fig.savefig(f"{out}.{e}", dpi=600, bbox_inches="tight")
