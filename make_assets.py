"""Writes the data files and result tables used by report/main.tex. Run after analysis.py."""
import csv, json, statistics as st
A=json.load(open("data/analysis.json")); D=A["dyn_energy_per_query_J"]; G=A["energy_per_query_J"]
R=list(csv.DictReader(open("data/measurements.csv"))); F="report/figures/"
M=["0.5B","1.5B","3B"]; C="dyn_energy_per_query_J"
def s(m,ph): return [r for r in R if r["model"]==f"Qwen/Qwen2.5-{m}-Instruct" and r["phase"]==ph]
for m in M:
    k=m.replace(".","")
    for var,fix,val in (("n_in","n_out_target","128"),("n_out_target","n_in","256")):
        pts=sorted({int(r[var]) for r in s(m,"grid")})
        with open(f"{F}{var}_{k}.dat","w") as f:
            f.write("x y sd\n")
            for x in pts:
                v=[float(r[C]) for r in s(m,"grid") if int(r[var])==x and r[fix]==val]; f.write(f"{x} {st.mean(v)} {st.stdev(v)}\n")
    b=D[m]["M1 input+output"]["beta"]; e0=D[m]["E_ref"]
    with open(f"{F}dolly_{k}.dat","w") as f:
        f.write("e b0 m1\n")
        for r in s(m,"dolly"):
            i,o=float(r["n_in"]),float(r["n_out"]); f.write(f"{r[C]} {e0*i/256} {b['1']+b['i']*i/1000+b['o']*o/1000}\n")
names=[("B0 proportional",r"B0: $\propto n_i$ \cite{sharma2026}"),("C constant","C: constant"),("B1 input-linear",r"B1: $1,n_i$"),
       ("O1 output-only",r"O1: $1,n_o$"),("M1 input+output",r"\textbf{M1: $1,n_i,n_o$}"),("M2 full quadratic","M2: full quadratic")]
with open("report/tab_results.tex","w") as f:
    for k,n in names:
        f.write(n+"".join(f" & {D[m][k]['MAPE']:.1f} & {D[m][k]['MAE']:.1f} & ${D[m][k]['R2']:.2f}$" for m in M)+r" \\"+"\n")
    f.write(r"\bottomrule"+"\n")   # kept in this file: a rule directly after \\input breaks booktabs
with open("report/tab_ablation.tex","w") as f:
    for k,n in [("M2 full quadratic","M2 (all terms)"),("M2 - i",r"$-\,n_i$"),("M2 - o",r"$-\,n_o$"),("M2 - ii",r"$-\,n_i^2$"),("M2 - io",r"$-\,n_in_o$"),("M2 - oo",r"$-\,n_o^2$"),("M1 input+output","M1")]:
        f.write(n+"".join(f" & {D[m][k]['MAPE']:.1f} & {D[m][k]['cvMAE']:.1f}" for m in M)+r" \\"+"\n")
    f.write(r"\bottomrule"+"\n")
for tag,cond in (("all",lambda o:True),("n_out>=32",lambda o:o>=32)):
    for m in M:
        g={}
        for r in s(m,"grid"):
            if cond(int(r["n_out_target"])): g.setdefault((r["n_in"],r["n_out_target"]),[]).append(float(r[C]))
        print(tag,m,"median CV %.3f"%st.median(st.stdev(v)/st.mean(v) for v in g.values()))
for q,b in (("nf4","1"),("fp16","4")): print(q,b,[round(st.mean(float(r["dur_s"]) for r in s("1.5B","robust") if r["quant"]==q and r["batch"]==b and r["n_in"]==i and r["n_out_target"]==o)/st.mean(float(r["dur_s"]) for r in s("1.5B","grid") if r["n_in"]==i and r["n_out_target"]==o),2) for i in ("256","1024") for o in ("32","128","512")])
print("dolly n_in<64:",sum(int(r["n_in"])<64 for r in s("3B","dolly")),"median n_in",st.median(int(r["n_in"]) for r in s("3B","dolly")))
