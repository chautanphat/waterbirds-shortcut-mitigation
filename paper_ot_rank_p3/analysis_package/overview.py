"""Recreate the cross-setting figure and check the Waterbirds group decomposition."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

root = Path(__file__).resolve().parent
dest = root / "figures"
dest.mkdir(exist_ok=True)
orig = pd.read_csv(root / "analysis/contrasts.csv").query("split=='test' and metric=='WGA' and loss=='CE'")
def estimates():
    for ds in ["Spawrious", "NICO_B2"]:
        frame = orig[orig.dataset == ds].set_index("contrast")
        yield [frame.loc[key, ["s1","s2","s3","s4","s5"]].to_numpy(float) for key in ["B-F","A-B"]]
    for d in ["knn", "waterbirds"]:
        frame = pd.read_csv(root / d / "results/contrasts.csv").query("stage=='best' and metric=='wga'").set_index("contrast")
        yield [frame.loc[key, ["s"+str(i) for i in range(41001,41006)]].to_numpy(float) for key in ["R_CE","G_CE"]]

x = np.asarray(list(estimates()))
assert x.shape == (4,2,5) and (x[:,0,:]>0).all()
means = x.mean(axis=2)
half = t.ppf(.975,4) * x.std(axis=2,ddof=1) / np.sqrt(5)
mpl.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":8.4,
                     "text.color":"#162F44","xtick.color":"#28475C","ytick.color":"#162F44"})
fig,axes = plt.subplots(1,2,figsize=(5.95,1.83))
fig.subplots_adjust(left=.268,right=.982,bottom=.216,top=.78,wspace=.15)
for j,ax in enumerate(axes):
    ax.set_xlim(-13,23)
    ax.set_ylim(3.5,-.5)
    ax.set_yticks(range(4),["Spawrious   OT","NICO++   OT","NICO++   5-NN","Waterbirds   OT"] if not j else [""]*4)
    ax.set_xticks([-10,0,10,20])
    ax.tick_params(length=0,pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in [0,2]:
        ax.axhspan(i-.5,i+.5,color="#eff3f6",lw=0)
    ax.axvline(0,color="#677b89",lw=.8,ls="--")
    col = ["#134674","#b44816"][j]
    ax.set_title(["Reversal penalty  B − F","Ranking gain  A − B"][j],fontsize=9.2,weight="bold",color=col,pad=6)
    ax.errorbar(means[:,j],np.arange(4),xerr=half[:,j],fmt=["o","s"][j],ms=4.8,
                elinewidth=1.5,capsize=3,capthick=1.1,color=col)
fig.savefig(dest/"overview.pdf",bbox_inches="tight",pad_inches=.035)
plt.close(fig)
g = pd.read_csv(root/"waterbirds/results/group_metrics.csv").query("stage=='best'").copy()
g[["loss","arm","seed"]] = g.job.str.split("_",expand=True)
v = g[g.loss=='CE'].pivot(index=["seed","group"],columns="arm",values="accuracy")
old = v.loc[v.groupby("seed").B.idxmin()]
gap = old.A.mean()-v.groupby("seed").A.min().mean()
gain = (old.A-old.B).mean()
assert np.isclose(gain-gap,means[-1,1])
print("CE group means\n",v.groupby("group").mean())
print("Waterbirds gain on previous minimum, gap, WGA gain",gain,gap,gain-gap)
print("CE R and G means\n",means)
