"""Draws the README figures from data/measurements.csv and data/analysis.json. Run after analysis.py."""
import csv, json, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"0.5B": "#257DE0", "1.5B": "#F47230", "3B": "#00B894"}
COL = "dyn_energy_per_query_J"
rows = [r for r in csv.DictReader(open("data/measurements.csv")) if r["phase"] == "grid"]
A = json.load(open("data/analysis.json"))
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E6E6E6", "axes.axisbelow": True})

def series(model, var, fixed, value):
    """Mean and SD of energy against one length, with the other length held fixed."""
    cells = {}
    for r in rows:
        if r["model"] == f"Qwen/Qwen2.5-{model}-Instruct" and int(r[fixed]) == value:
            cells.setdefault(int(r[var]), []).append(float(r[COL]))
    x = sorted(cells)
    return x, [st.mean(cells[k]) for k in x], [st.stdev(cells[k]) for k in x]

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
eref = A[COL]["3B"]["E_ref"]
for m, c in COLORS.items():
    for ax, args in zip(axes, (("n_in", "n_out_target", 128), ("n_out_target", "n_in", 256))):
        x, y, e = series(m, *args)
        ax.errorbar(x, y, yerr=e, color=c, marker="o", lw=2, capsize=3, label=f"Measured, {m}")
axes[0].plot([0, 2048], [0, eref * 8], "--", color="#555555", label="Input-only rule, 3B")
axes[1].axhline(eref, ls="--", color="#555555")
axes[0].set(title="Longer prompt (output fixed at 128)", xlabel="Input tokens", ylabel="Dynamic GPU energy (J/query)", ylim=(0, 1100))
axes[1].set(title="Longer answer (input fixed at 256)", xlabel="Output tokens")
axes[0].legend(frameon=False, loc="upper right", fontsize=10)
fig.tight_layout(); fig.savefig("figures/energy_vs_length.png", dpi=160); plt.close(fig)

names = ["Short Q&A", "Chat", "Long generation", "Long context"]
labels = ["Short Q&A\n(64 in, 32 out)", "Chat\n(256 in, 128 out)", "Long generation\n(64 in, 512 out)", "Long context\n(2048 in, 32 out)"]
meas = [A["water"][f"1.5B|{n}"]["mL"]["Virginia"] for n in names]
rule = [A["water"][f"1.5B|{n}"]["B0_mL"]["Virginia"] for n in names]
fig, ax = plt.subplots(figsize=(8, 4))
for off, v, c, lab in ((-.2, meas, "#257DE0", "From measured energy"), (.2, rule, "#F47230", "Input-only rule")):
    b = ax.barh([i + off for i in range(4)], v, .36, color=c, label=lab)
    ax.bar_label(b, fmt="%.3f", padding=4, fontsize=10)
ax.set_yticks(range(4)); ax.set_yticklabels(labels); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set(xlabel="Water (mL/query), 1.5B model, Virginia parameters", xlim=(0, 1.35)); ax.legend(frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig("figures/water_per_query.png", dpi=160)
