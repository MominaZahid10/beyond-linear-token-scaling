"""Energy models, ablation, water chain, Sobol. Usage: python analysis.py data/measurements.csv
Models are fitted on the controlled grid only; Dolly prompts are used only for testing."""
import csv, json, sys
import numpy as np
RNG = np.random.default_rng(22)
NUM = ["batch","n_in","n_out_target","n_out","rep","energy_J","dur_s","dyn_energy_J","energy_per_query_J","dyn_energy_per_query_J","temp_C"]
rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows:
    for k in NUM: r[k] = float(r[k])
MODELS = ["0.5B","1.5B","3B"]
def sel(m, phase, **kw):
    return [r for r in rows if r["model"] == f"Qwen/Qwen2.5-{m}-Instruct" and r["phase"] == phase and all(r[k]==v for k,v in kw.items())]
def arr(s, col): return np.array([r["n_in"] for r in s]), np.array([r["n_out"] for r in s]), np.array([r[col] for r in s])

# ---- candidate energy models (i, o in kilotokens for conditioning) ----
T = {"1":lambda i,o:np.ones_like(i),"i":lambda i,o:i,"o":lambda i,o:o,"ii":lambda i,o:i*i,"io":lambda i,o:i*o,"oo":lambda i,o:o*o}
SPECS = {"B1 input-linear":["1","i"], "O1 output-only":["1","o"], "M1 input+output":["1","i","o"],
         "M2 full quadratic":["1","i","o","ii","io","oo"],
         "M2 - i":["1","o","ii","io","oo"],"M2 - o":["1","i","ii","io","oo"],"M2 - ii":["1","i","o","io","oo"],
         "M2 - io":["1","i","o","ii","oo"],"M2 - oo":["1","i","o","ii","io"]}
def X(terms,i,o): return np.column_stack([T[t](i/1000,o/1000) for t in terms])
def fit(terms,i,o,e): return np.linalg.lstsq(X(terms,i,o),e,rcond=None)[0]
def metrics(e,p): return dict(MAPE=100*np.mean(abs(p-e)/e), MAE=np.mean(abs(p-e)), wMAPE=100*abs(p-e).sum()/e.sum(), R2=1-((e-p)**2).sum()/((e-e.mean())**2).sum())
def boot_mape(e,p,n=2000):
    k=RNG.integers(0,len(e),(n,len(e))); a=abs(p-e)/e
    return np.percentile(100*a[k].mean(1),[2.5,97.5])
REF=(256,128)   # anchor cell for the proportional baseline; n_in is the grid level closest to Sharma et al.'s 300
out={}
for col in ["dyn_energy_per_query_J","energy_per_query_J"]:
    out[col]={}
    for m in MODELS:
        i,o,e=arr(sel(m,"grid"),col); di,do,de=arr(sel(m,"dolly"),col)
        eref=e[(i==REF[0])&(o==REF[1])].mean()
        R={"E_ref":eref}
        for ref_o in (32,128,512):
            p=e[(i==256)&(o==ref_o)].mean()*di/256
            R[f"B0 ref_out={ref_o}"]={**metrics(de,p)}
        p=eref*di/REF[0]; R["B0 proportional"]={**metrics(de,p),"CI":boot_mape(de,p).tolist()}
        p=np.full_like(de,e.mean()); R["C constant"]={**metrics(de,p),"CI":boot_mape(de,p).tolist()}
        for name,t in SPECS.items():
            b=fit(t,i,o,e); p=X(t,di,do)@b
            # leave-one-cell-out CV on the grid
            cv=np.zeros_like(e)
            for ci,co in {(a,c) for a,c in zip(i,o)}:
                h=(i==ci)&(o==co); cv[h]=X(t,i[h],o[h])@fit(t,i[~h],o[~h],e[~h])
            R[name]={**metrics(de,p),"CI":boot_mape(de,p).tolist(),"cvMAE":float(abs(cv-e).mean()),"cvR2":metrics(e,cv)["R2"],"beta":dict(zip(t,b.tolist()))}
        # coefficient CIs: resample repetitions within each cell
        cells=[np.where((i==a)&(o==c))[0] for a,c in sorted({(a,c) for a,c in zip(i,o)})]
        for name in ("M1 input+output","M2 full quadratic"):
            B=[]
            for _ in range(2000):
                k=np.concatenate([RNG.choice(c,len(c)) for c in cells]); B.append(fit(SPECS[name],i[k],o[k],e[k]))
            R[name]["betaCI"]={t:np.percentile(np.array(B)[:,j],[2.5,97.5]).tolist() for j,t in enumerate(SPECS[name])}
        # variance share in the balanced grid (main effects from cell means, orthogonal design)
        M=np.array([[e[(i==a)&(o==c)].mean() for c in (1,32,128,512)] for a in (64,256,1024,2048)]); g=M.mean()
        sst=((M-g)**2).sum(); R["grid_share"]={"input":4*((M.mean(1)-g)**2).sum()/sst,"output":4*((M.mean(0)-g)**2).sum()/sst}
        R["grid_share"]["interaction"]=1-sum(R["grid_share"].values())
        R["dolly_r2_out"]=np.corrcoef(do,de)[0,1]**2; R["dolly_r2_in"]=np.corrcoef(di,de)[0,1]**2; R["dolly_capped"]=int((do==256).sum())
        out[col][m]=R
# ---- robustness on 1.5B ----
rob={}
for col in ["dyn_energy_per_query_J","energy_per_query_J"]:
    for i in (256,1024):
        for o in (32,128,512):
            f=lambda s:np.mean([r[col] for r in s])
            b=f(sel("1.5B","grid",n_in=i,n_out_target=o))
            rob[f"{col}|{i}|{o}"]=dict(base=b,batch4=f(sel("1.5B","robust",n_in=i,n_out_target=o,batch=4))/b,nf4=f(sel("1.5B","robust",n_in=i,n_out_target=o,quant="nf4"))/b)
out["robust"]=rob
# ---- water: W[mL] = E[J]/3600 * (WUE + PUE*EWIF)   (Wh * L/kWh = mL); parameters from Sharma et al. 2026 ----
WUE,PUE=1.15,1.09
EWIF={"Oregon":.30,"Iowa":.57,"Arizona":1.43,"Virginia":1.53}
K={r:(WUE+PUE*v)/3600 for r,v in EWIF.items()}; out["K_mL_per_J"]=K
ARCH={"Short Q&A":(64,32),"Chat":(256,128),"Long generation":(64,512),"Long context":(2048,32)}
w={}
for m in MODELS:
    i,o,e=arr(sel(m,"grid"),"dyn_energy_per_query_J"); eref=out["dyn_energy_per_query_J"][m]["E_ref"]
    b=fit(SPECS["M1 input+output"],i,o,e)
    for n,(a,c) in ARCH.items():
        meas=e[(i==a)&(o==c)].mean(); p0=eref*a/REF[0]; p1=float((X(SPECS["M1 input+output"],np.array([a]),np.array([c]))@b)[0])
        w[f"{m}|{n}"]=dict(meas_J=meas,B0_J=p0,M1_J=p1,B0_err=100*(p0/meas-1),M1_err=100*(p1/meas-1),mL={r:meas*k for r,k in K.items()},B0_mL={r:p0*k for r,k in K.items()})
out["water"]=w
# ---- first-order/total Sobol indices of per-query water under M1, 1.5B ----
def sobol(f,d,n=2**17):
    A,B=RNG.random((n,d)),RNG.random((n,d)); fa,fb=f(A),f(B); V=np.var(np.r_[fa,fb]); S,ST=[],[]
    for j in range(d):
        C=A.copy(); C[:,j]=B[:,j]; fc=f(C); S.append(np.mean(fb*(fc-fa))/V); ST.append(np.mean((fa-fc)**2)/2/V)
    return S,ST
tri=lambda u,a,c,b:np.where(u<(c-a)/(b-a),a+np.sqrt(u*(b-a)*(c-a)),b-np.sqrt((1-u)*(b-a)*(b-c)))
sob={}
for m in MODELS:
    di,do,_=arr(sel(m,"dolly"),"dyn_energy_per_query_J"); b=np.array(list(out["dyn_energy_per_query_J"][m]["M1 input+output"]["beta"].values()))
    q=lambda a,u:np.sort(a)[np.minimum((u*len(a)).astype(int),len(a)-1)]
    f=lambda U:np.maximum(b[0]+b[1]*q(di,U[:,0])/1000+b[2]*q(do,U[:,1])/1000,0)/3600*(tri(U[:,3],1.035,1.15,1.265)+tri(U[:,4],1.04,1.09,1.14)*(.30+1.5*U[:,2]))
    S,ST=sobol(f,5); sob[m]={"factors":["n_in","n_out","EWIF","WUE","PUE"],"S1":S,"ST":ST}
    out["dyn_energy_per_query_J"][m]["dolly_in_out_corr"]=np.corrcoef(di,do)[0,1]
out["sobol"]=sob
json.dump(out,open("data/analysis.json","w"),indent=1,default=float)
if __name__=="__main__":
    for col in list(out)[:2]:
        for m in MODELS:
            R=out[col][m]; print("\n##",col,m,"Eref %.0f"%R["E_ref"],"share",{k:round(v,3) for k,v in R["grid_share"].items()},"r2out %.3f r2in %.3f"%(R["dolly_r2_out"],R["dolly_r2_in"]))
            for k,v in R.items():
                if isinstance(v,dict) and "MAPE" in v: print(f"{k:20s} MAPE {v['MAPE']:7.1f} {np.round(v.get('CI',[0,0]),1)} wMAPE {v['wMAPE']:6.1f} MAE {v['MAE']:6.1f} R2 {v['R2']:7.3f} cvMAE {v.get('cvMAE',0):6.1f} cvR2 {v.get('cvR2',0):.3f}")
            for n in ("M1 input+output","M2 full quadratic"): print(n,{t:(round(R[n]['beta'][t],1),np.round(c,1).tolist()) for t,c in R[n]["betaCI"].items()})
    for k,v in rob.items(): print(k,{a:round(float(b),2) for a,b in v.items()})
    for k,v in w.items(): print(k,{a:(round(float(b),1) if not isinstance(b,dict) else {x:round(float(y),3) for x,y in b.items()}) for a,b in v.items()})
    for m in MODELS: print(m,np.round(sob[m]["S1"],3),np.round(sob[m]["ST"],3))
