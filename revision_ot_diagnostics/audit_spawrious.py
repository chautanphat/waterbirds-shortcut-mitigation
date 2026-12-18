"""Audit the Spawrious fits and render the paired assignment comparisons."""
from hashlib import sha256
from itertools import product
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import t

from b2_replication.compare_losses import SEEDS, METRICS, read_csv
from make_direction1_paper_figures import BLUE, RUST, ROOT, EVIDENCE, OUT, plt

ARCHIVE = ROOT / "revision_ot_diagnostics/incoming_zips/Spawrious_R6_AB_v1_results.zip"
SHA = "72caa4b9d320f76b4990995e47ce11aaf5f63f739b5b6e1045ff68d4f1461bc1"
SECTIONS = ROOT / "paper_ot_diagnostics/sections"
SPAW = EVIDENCE / "spawrious_ab"


def audit(archive):
    status = json.loads(archive.read("status.json"))
    hashes = archive.read("protocol/hashes.json")
    assert status["complete"] and status["fits"] == 20 and sha256(hashes).hexdigest() == status["protocol"]
    for name, expected in json.loads(hashes).items():
        assert sha256(archive.read("protocol/" + name)).hexdigest() == expected
    manifest = read_csv(archive, "protocol/manifest.csv")
    assert len(manifest) == 4800 and manifest.sha256.is_unique and manifest.rgb_sha256.is_unique
    assert manifest.archive_member.is_unique
    train = manifest.loc[manifest.split == "train"].reset_index(drop=True)
    scores = read_csv(archive, "protocol/sampling_probabilities.csv")
    assigned = read_csv(archive, "assignments.csv")
    for frame in [scores, assigned]:
        for col in ["y", "group", "archive_member"]:
            np.testing.assert_array_equal(train[col], frame[col])
    p = scores.matched.to_numpy()
    g = train.group.to_numpy()
    np.testing.assert_allclose(np.bincount(train.y, weights=p), [0.25]*4)
    ceiling = 1 / np.sum(0.25**2 / np.bincount(train.y))
    np.testing.assert_allclose(1/(p @ p)/ceiling, 0.43)
    for seed in SEEDS:
        rng = np.random.default_rng([20261210, seed])
        shuffled = p.copy()
        for group in range(16):
            ids = np.flatnonzero(g == group)
            shuffled[ids] = rng.permutation(p[ids])
        np.testing.assert_array_equal(assigned[f"A_{seed}"], p)
        np.testing.assert_array_equal(assigned[f"B_{seed}"], shuffled)
    pred = read_csv(archive, "predictions.csv")
    runs, groups = [], []
    assert len(pred) == 20 * (1600 + 800)
    for seed, arm, loss in product(SEEDS, "AB", ["CE", "DRO"]):
        prefix = f"runs/{seed}_{arm}_{loss}/"
        done = json.loads(archive.read(prefix+"done.json"))
        cfg = done["config"]
        assert (cfg["seed"], cfg["arm"], cfg["loss"], cfg["epochs"]) == (seed, arm, loss, 100)
        assert cfg["rho"] == (0.5 if loss == "DRO" else 0) and cfg["identity"] == status["protocol"]
        history = read_csv(archive, prefix+"history.csv")
        np.testing.assert_array_equal(history.epoch, np.arange(100))
        winner = history.sort_values(["val_wga", "val_avg", "epoch"], ascending=[False, False, True]).iloc[0]
        assert winner.epoch == done["best_epoch"]
        for split, count in [("test", 100), ("validation_audit", 50)]:
            keys = dict(seed=seed, arm=arm, loss=loss, split=split)
            fit = pred.query("seed==@seed and arm==@arm and loss==@loss and split==@split")
            fit = fit.set_index("archive_member", verify_integrity=True).sort_index()
            truth = manifest.loc[manifest.split == split].set_index("archive_member").sort_index()
            pd.testing.assert_frame_equal(fit[["y", "group"]], truth[["y", "group"]])
            np.testing.assert_array_equal(fit.group.value_counts().sort_index(), [count]*16)
            acc = fit.pred.eq(fit.y).groupby(fit.group).mean()*100
            if split == "test":
                assert set(acc[acc == acc.min()].index) <= {6, 7}
            groups.append(pd.DataFrame(dict(**keys, group=acc.index, accuracy=acc.values)))
            omitted = {f"omit_{breed}": acc[acc.index//4 != y].min()
                       for y, breed in train[["y", "breed"]].drop_duplicates().itertuples(index=False)}
            runs.append(dict(**keys, best_epoch=done["best_epoch"], wga=acc.min(),
                             worst4=acc.nsmallest(4).mean(), overall=acc.mean(), **omitted))
    runs = pd.DataFrame(runs)
    index = ["seed","arm","loss","split"]
    reported = read_csv(archive, "metrics.csv").set_index(index).sort_index()
    np.testing.assert_allclose(runs.set_index(index).sort_index()[reported.columns], reported)
    cells = train.groupby(["group", "breed", "scene"]).size().rename("n_train").reset_index()
    cells["mass"] = np.bincount(g, weights=p)*100
    return runs, pd.concat(groups).merge(cells, on="group", validate="many_to_one")


def contrasts(df):
    wide = df.pivot(index="seed", columns=["loss","arm"], values=METRICS)
    effects = {}
    for loss in ("CE", "DRO"):
        effects[loss] = wide.xs((loss,"A"), axis=1, level=[1,2]) - wide.xs((loss,"B"), axis=1, level=[1,2])
    effects["I"] = effects["DRO"] - effects["CE"]
    return effects


def interval(series):
    radius = t.ppf(.975, len(series)-1) * series.sem()
    return series.mean()-radius, series.mean()+radius


def plot(effects):
    truck = pd.read_csv(EVIDENCE/"abc_retraining/abc_paired_results.csv")
    truck = truck.query("dataset == 'Truck-rare' and contrast == 'A-B'").delta_wga
    plt.rcParams.update({"pdf.fonttype":42})
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 3.65), height_ratios=[5,2])
    fig.subplots_adjust(left=.27, right=.975, bottom=.13, top=.92, hspace=.54)
    above = [("Truck-rare   Fast-DRO", truck, BLUE)]
    for name, group in effects.items():
        above.extend([(name+"   Fast-DRO", group["DRO"].wga, BLUE), (name+"   CE", group["CE"].wga, RUST)])
    below = [(name,group["I"].wga,"#554078") for name,group in effects.items()]
    titles = ["Within-group assignment effect (A − B)", "Interaction (Fast-DRO effect − CE effect)"]
    for ax, rows, title in zip(axes,[above,below],titles):
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold", pad=7)
        ax.axvline(0, color="#354655", lw=1)
        ax.set_yticks(range(len(rows)), [row[0] for row in rows])
        ax.set_ylim(len(rows)-.5,-.5)
        ax.set_xlim(-15,40)
        ax.set_xticks(range(-10,41,10))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dfe5e9", lw=.6)
        ax.spines[["left","top","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#b4bdc4")
        ax.tick_params(length=0, labelsize=9)
        for y, (_,values,color) in enumerate(rows):
            lo,hi = interval(values)
            ax.hlines(y,lo,hi,color=color,lw=1.6)
            ax.vlines([lo,hi],y-.11,y+.11,color=color,lw=1)
            ax.scatter(values,y-.21+np.linspace(-.075,.075,len(values)),s=11,color=color)
            ax.scatter(values.mean(),y,marker="D",s=34,color=color,edgecolor="white",lw=.7,zorder=4)
    axes[1].set_xlabel("Difference in test WGA (percentage points)",fontsize=9)
    fig.savefig(OUT/"assignment_by_loss.pdf",metadata={"CreationDate":None})
    plt.close(fig)


def signed(value):
    return "$" + f"{value:+.2f}" + "$"


def write_tables(datasets, effects, groups):
    lines = [r"\begin{table}[tbp]\centering\small",
             r"\caption{Paired test results over five seeds per allocation. A and B are mean WGA in percent. The remaining columns give paired differences in percentage points with 95\% intervals for WGA. $I$ uses Fast-DRO minus CE.}",
             r"\label{tab:abc_loss}\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}llrrrcrr@{}}\toprule",
             r"Allocation & Loss & A & B & $\Delta$WGA & 95\% interval & $\Delta$Worst-4 & $\Delta$Avg \\",
             r"\midrule"]
    for name, df in datasets.items():
        means = df.groupby(["loss","arm"]).wga.mean()
        for loss, effect in effects[name].items():
            lo,hi = interval(effect.wga)
            label = {"DRO":"Fast-DRO","CE":"CE","I":"$I$"}[loss]
            ab = ["--","--"] if loss == "I" else [f"{means[loss,arm]:.1f}" for arm in "AB"]
            fields = [name if loss=="CE" else "", label, *ab, signed(effect.wga.mean()), f"$[{lo:.2f},{hi:.2f}]$",
                      signed(effect.worst4.mean()),signed(effect.overall.mean())]
            lines.append(" & ".join(fields)+r" \\")
        lines.append(r"\midrule")
    lines[-1]=r"\bottomrule\end{tabular}\end{table}"
    (SECTIONS/"05_abc_loss_table.tex").write_text("\n".join(lines)+"\n",encoding="utf8")
    lines = [r"\section{Within-group assignment across losses}",
             r"\label{app:spawrious}",
             r"\begin{table}[!ht]\centering\small\setlength{\tabcolsep}{5pt}",
             r"\caption{Paired test WGA differences in percentage points. $I$ is the Fast-DRO difference minus the CE difference for each seed. Seeds pair fits within each allocation.}",
             r"\begin{tabular}{@{}lrrrrrr@{}}\toprule",
             r" & \multicolumn{3}{c}{NICO++ B2} & \multicolumn{3}{c}{Spawrious} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Seed & CE & Fast-DRO & $I$ & CE & Fast-DRO & $I$ \\\midrule"]
    for seed in SEEDS:
        values = [round(group[key].loc[seed,"wga"]) for group in effects.values() for key in ("CE","DRO","I")]
        lines.append(" & ".join([str(seed)]+["$"+f"{v:+d}"+"$" if v else "0" for v in values])+r" \\")
    lines.extend([r"\bottomrule\end{tabular}\end{table}",
        r"\begin{figure}[!ht]\centering",
        r"\includegraphics[width=.96\linewidth]{figures/direction1_abc_retraining.pdf}",
        r"\caption{Fast-DRO assignment experiments with three arms. Lines connect models sharing a seed. C permutes weights within classes and can change group mass. The lower panels give differences and paired 95\% intervals.}\end{figure}",
        r"\clearpage",
        r"\begin{table}[!ht]\centering\small\setlength{\tabcolsep}{5pt}",
        r"\caption{Spawrious group results. $n$ counts training images and mass is the percentage of draws under either assignment. Accuracy is averaged over five seeds on 100 test images per group. WGA is computed before averaging over seeds.}",
        r"\begin{tabular}{@{}llrrrrrr@{}}\toprule",
        r" & & & & \multicolumn{2}{c}{CE} & \multicolumn{2}{c}{Fast-DRO} \\",
        r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"Breed & Scene & $n$ & Mass & A & B & A & B \\\midrule"])
    table = groups.query("split=='test'").pivot_table(index=["group","breed","scene","n_train","mass"],columns=["loss","arm"],values="accuracy")
    for (gid,breed,scene,n,mass), row in table.iterrows():
        if gid and gid%4==0:
            lines.append(r"\addlinespace[3pt]")
        fields=[breed if gid%4==0 else "",scene,str(n),f"{mass:.2f}"]+[f"{row[loss,arm]:.1f}" for loss in ["CE","DRO"] for arm in "AB"]
        lines.append(" & ".join(fields)+r" \\")
    lines.extend([r"\bottomrule\end{tabular}\end{table}",
        r"\paragraph{Group variation.} For dachshund on snow, A improves on B by 7.4 points under CE and 8.2 under Fast-DRO. On the beach the corresponding gains are 5.4 and 5.2 points. All four corgi groups have lower mean accuracy under A than B with Fast-DRO. The WGA gains therefore coexist with smaller losses in other groups.",
        r"\paragraph{Independent Spawrious audit.} After selecting all 20 checkpoints, we evaluated them on a separate 800-image audit split (50 per group). The mean A--B gains were 3.60 WGA points under CE and 7.20 under Fast-DRO. The audit interaction was $+3.60$ points ($[-0.48,7.68]$). Both the audit and test intervals include zero. The primary comparison uses the 1,600 test images.",
        r"\paragraph{Sampler verification.} With 2,000 draws per epoch, the expected number of distinct training images is 1,000.83 under A and B. The five permutations move between 26.46\% and 28.02\% of probability mass across image IDs in total variation. Each group retains its full multiset of probabilities."])
    (SECTIONS/"12_spawrious.tex").write_text("\n".join(lines)+"\n",encoding="utf8")


def main():
    assert sha256(ARCHIVE.read_bytes()).hexdigest()==SHA
    SPAW.mkdir(parents=True,exist_ok=True)
    with ZipFile(ARCHIVE) as archive:
        runs, groups = audit(archive)
        for split, fits in runs.groupby("split"):
            summary = read_csv(archive,split+"_summary.csv").set_index(["metric","contrast"])
            for key, effect in contrasts(fits).items():
                contrast = "interaction_DRO_minus_CE" if key=="I" else "A-B_"+key
                for metric in METRICS:
                    series = effect[metric]
                    np.testing.assert_allclose([series.mean(), *interval(series)],
                        summary.loc[(metric,contrast),["mean","ci95_low","ci95_high"]],atol=1e-10)
    runs.to_csv(SPAW/"run_metrics.csv",index=False)
    groups.to_csv(SPAW/"group_metrics.csv",index=False)
    b2 = pd.read_csv(EVIDENCE/"b2_replication/p0_p1_comparison/run_metrics.csv").query("arm in ['A','B']").copy()
    b2["loss"] = b2.stage.map({"P0":"DRO","P1":"CE"})
    datasets = {"NICO++ B2":b2, "Spawrious":runs.query("split=='test'")}
    effects = {name:contrasts(df) for name,df in datasets.items()}
    pd.concat({(name,loss):d for name,group in effects.items() for loss,d in group.items()},
              names=["dataset","contrast","seed"]).to_csv(SPAW/"paired_cross_loss.csv")
    write_tables(datasets,effects,groups)
    plot(effects)
    print("Verified 20 Spawrious fits, 48,000 predictions and all paired metrics for both splits.")


if __name__ == "__main__":
    main()
