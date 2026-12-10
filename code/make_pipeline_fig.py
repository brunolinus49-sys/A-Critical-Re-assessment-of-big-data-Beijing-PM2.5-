"""Draws the block diagram of the experimental pipeline (Figure 1)."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import *
style()
fig, ax = plt.subplots(figsize=(10, 4.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
def box(x, y, w, h, title, body, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec=c, lw=1.8))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8.5, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 6.2, body, ha="center", va="top", fontsize=7, color=INK2, linespacing=1.35)
def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
box(1, 15, 15, 16, "Data resource", "UCI Beijing Multi-Site\n12 sites x 35,064 h\n420,768 records\n6 pollutants + 6 met", PAL[0])
box(21, 15, 16, 16, "S1 Audit & EDA", "missingness / MCAR test\nexposure & exceedance\nSpearman, Kruskal-Wallis\nreplicate 9.9% headline", PAL[1])
box(42, 27, 18, 15, "S2 Met. adjustment", "(a) kernel (paper analogue)\n(b) GBM adjustment\n(c) ML de-weathering\nblock bootstrap, Theil-Sen", PAL[2])
box(42, 4, 18, 16, "S3 AI forecasting", "1-24 h ahead, 6 models\nchronological split\nDM tests, exceedance F1\nSHAP explanations", PAL[6])
box(65, 15, 15, 16, "S4 Sensor net.", "station clustering\nvirtual sensors\n(leave-one-site-out)", PAL[4])
box(84, 15, 15, 16, "Advice to SSC", "comparative evaluation\nLSEPP risk register\nrecommendations", PAL[5])
arrow(16.8, 23, 20.2, 23); arrow(37.8, 25, 41.2, 33); arrow(37.8, 21, 41.2, 13)
arrow(60.8, 33, 64.2, 25); arrow(60.8, 13, 64.2, 21); arrow(80.8, 23, 83.2, 23)
savefig(fig, "pipeline.png")
