# =============================================================================
# SDH -> cognitive decline / symptoms -> chronic pain: two-part SEMs (BrainLat)
# DECEMBER DATA VERSION (16 Dec 2026) - copy of SDH_Pain_SEM_models_ranked.py
# -----------------------------------------------------------------------------
# Same models, estimator (semopy, complete cases) and bootstrap as the November
# script. Changes:
#   1. Data: "Centralized data December 2026.xlsx", sheet "data" (header in row
#      2), read once by load_data() in CELL 0. Sex from demo_sex (1 = F, 2 = M;
#      Sex_1F_2M is not in the file). Duplicate IDs (MA499, MA500): the most
#      complete row is kept.
#   2. Outputs: OUTDIR\<model tag>\ (one folder per model).
#   3. S1: site dummies built from the data (every site with >= 10 CN + AD
#      participants; reference CU), because December adds the TA and RE sites.
#   4. The "expected" N / chi2 values in the cell headers are the NOVEMBER
#      values, kept for comparison; December values differ.
#   WARNING (16 Dec 2026): in the participants added in December, alimentacion,
#   bienes, educacion, NSE_subjetivo and trabajo_infancia correlate NEGATIVELY
#   with dinero and msoc_fin_0 (positively in November): they seem to be scored
#   differently. load_data() prints this check. Until the data team fixes it,
#   results that include the new participants are not trustworthy.
# =============================================================================
# NOVEMBER SCRIPT HISTORY
# Models ordered from BEST to WORST results (Dec 2026). Each #%% cell runs on its own
# after CELL 0.
# -----------------------------------------------------------------------------
# CORRECTED VERSION (14 Dec 2026)
#   1. Pain frequency recoded in every cell. The raw CP_Frequency codes are
#      1 = daily, 2 = 1-2/week, 3 = 3-4/week, 4 = 6-10/week (not in order).
#      Recoded so higher = more often: 1-2/wk = 1, 3-4/wk = 2, 6-10/wk = 3, daily = 4.
#      Only the frequency outcome changes; presence, sites and intensity do not.
#   2. Rank 2's NPI -> frequency result (-0.079) came from the old coding and is
#      gone after recoding (0.030, p_FDR .38): removed from the key results.
#   3. New cell S1: Rank 1 + site (ID prefix) as covariate (sensitivity analysis).
#   4. New cell F1: path diagram of the main model (Rank 1), drawn from its CSV.
#   Expected values marked "recoded" were checked with an independent ML
#   estimator (same chi2 as semopy for the original Rank 1: 826.25 / 497.81).
#   Ranks 3-6: Part 1 is unchanged; Part 2 chi2 and frequency effects will
#   differ slightly from the values written in their headers.
# =============================================================================
# CELL 0 - SETUP (run this first): output folder and saving / plotting helpers.
# Every model cell below saves, into OUTDIR:
#   <tag>_effects_FDR.csv  all effects with bootstrap CIs, p_boot, p_FDR
#   <tag>_fit.csv          chi2, DoF, CFI, RMSEA for Part 1 and Part 2
#   <tag>_forest.png       forest plot: one panel per outcome, filled = survives FDR
# =============================================================================
OUTDIR = r"D:\brainlat\Datos CP\Actualización Diciembre 2026\Results SDH_Pain_december\December_results"
DATA_PATH = r"D:\brainlat\Datos CP\Actualización Diciembre 2026\Centralized data December 2026.xlsx"
NOV_PATH = r"D:\brainlat\Datos CP\Actualización Noviembre\ACEs_Novemeber_SDH_actualizado.xlsx"  # only for the SDH check
import os
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt

OUT_NAMES = {"CP_1": "Pain presence", "CP_Intensity": "Pain intensity",
             "Total_painfull_sites": "Painful sites", "CP_Frequency": "Pain frequency"}

_SDH = ["acceso_salud","alimentacion","bienes","dinero","educacion","eventos_traumaticos",
        "experiencias_infancia","NSE_subjetivo","trabajo_infancia","relaciones"]

def load_data():
    """December centralized file, returned with the columns the model cells expect
    (as in the November "data raw" sheet). Read once, then cached."""
    global _DATA
    if "_DATA" not in globals():
        d = pd.read_excel(DATA_PATH, sheet_name="data", header=1)    # row 1 = section names
        d["ID"] = d["ID"].astype(str)
        dup = d["ID"].duplicated(keep=False)
        if dup.any():                                                # keep the most complete row
            print("duplicate IDs, keeping the most complete row:", sorted(d.loc[dup, "ID"].unique()))
            d = (d.assign(_n=d.notna().sum(axis=1)).sort_values("_n", ascending=False)
                   .drop_duplicates("ID").drop(columns="_n").sort_index())
        d["Sex_1F_2M"] = d["demo_sex"]                               # 1 = F, 2 = M
        _DATA = d
        print("December data read:", len(d), "rows")
        check_sdh_direction(d)
    return _DATA.copy()

def check_sdh_direction(d):
    """Correlation of each SDH index with dinero in November vs December-added participants."""
    try:
        nov = set(pd.read_excel(NOV_PATH, sheet_name="data raw", usecols=["ID"])["ID"].astype(str))
    except Exception:
        print("SDH direction check skipped (November file not found)"); return
    new = ~d["ID"].isin(nov)
    tab = pd.DataFrame({g: d.loc[m, _SDH].corr()["dinero"] for g, m in
                        [("November participants", ~new), ("added in December", new)]}).round(2)
    print("SDH direction check - correlation with dinero:\n", tab.to_string())
    bad = tab.index[tab["added in December"] < -0.05].tolist()
    if bad:
        print("WARNING: in participants added in December these SDH indices go the opposite way:",
              ", ".join(bad), "-> results including them are not trustworthy until the data are fixed.")

def save_outputs(res, fits, outdir, tag, title, note=""):
    """Save the effects table, the fit table and a forest plot for one model, in outdir/<tag>/."""
    outdir = os.path.join(outdir, tag)
    os.makedirs(outdir, exist_ok=True)
    res.round(4).to_csv(os.path.join(outdir, f"{tag}_effects_FDR.csv"), index=False)
    pd.DataFrame(fits).to_csv(os.path.join(outdir, f"{tag}_fit.csv"), index=False)
    png = os.path.join(outdir, f"{tag}_forest.png")
    plot_forest(res, title, png, note)
    print("saved in", outdir, ":", f"{tag}_effects_FDR.csv,", f"{tag}_fit.csv,", f"{tag}_forest.png")

def plot_forest(res, title, path, note=""):
    """One panel per outcome (plus one for the a paths), both parts; filled = survives BH-FDR."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    r = res.copy()
    has_colon = r["effect"].str.contains(": ")
    r["panel"] = np.where(has_colon, r["effect"].str.split(": ").str[0], "a")
    r["label"] = np.where(has_colon, r["effect"].str.split(": ", n=1).str[1], r["effect"])
    panels = []
    for part in r["part"].unique():
        for p in r.loc[r["part"] == part, "panel"].unique():
            panels.append((part, p))
    ncol = 3; nrow = int(np.ceil(len(panels) / ncol))
    lo = min(r["ci_low"].min(), r["estimate"].min()); hi = max(r["ci_high"].max(), r["estimate"].max())
    pad = 0.08 * (hi - lo); xlim = (min(lo - pad, -0.05), max(hi + pad, 0.05))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.2 * nrow), squeeze=False)
    for ax, (part, p) in zip(axes.flat, panels):
        s = r[(r["part"] == part) & (r["panel"] == p)].reset_index(drop=True)
        y = np.arange(len(s))[::-1]
        sig = s["p_FDR"] < .05
        ax.axvline(0, color="0.6", lw=0.8, zorder=0)
        ax.hlines(y, s["ci_low"], s["ci_high"], color=np.where(sig, "#1f5fa8", "0.55"), lw=1.4)
        ax.scatter(s["estimate"], y, s=30, zorder=3, edgecolors=np.where(sig, "#1f5fa8", "0.45"),
                   facecolors=np.where(sig, "#1f5fa8", "white"), linewidths=1.2)
        ax.set_yticks(y); ax.set_yticklabels(s["label"], fontsize=9)
        ax.set_xlim(*xlim); ax.tick_params(axis="x", labelsize=8)
        pname = "SDH → mediators (a paths)" if p == "a" else OUT_NAMES.get(p, p)
        ax.set_title(f"{pname} — {part.title()}", loc="left", fontsize=10)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    foot = "Filled = survives BH-FDR (p_FDR < .05); open = does not. Lines: 95% bootstrap CI. " + note
    fig.text(0.01, 0.005, foot, fontsize=8.5, color="0.35", ha="left", va="bottom")
    fig.supxlabel("Standardized effect", fontsize=10, y=0.035)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=300)
    plt.close(fig)

os.makedirs(OUTDIR, exist_ok=True)
print("outputs will be saved in:", OUTDIR)

#%%
# MODEL LIST
#   1. One SDH factor -> parallel mediators (CDR, affective, NPI)   CN + AD        [main model]
#   2. Same as 1, all dementias                                      CN + AD + FTD  [robustness]
#   3. One SDH factor -> latent CDR                                  CN + AD        [baseline]
#   4. LPA SDH profiles (K = 2) -> latent CDR                        CN + AD        [thesis-style]
#   5. Material vs psychosocial SDH -> latent CDR                    CN + AD        [exploratory]
#   6. Material vs psychosocial SDH -> global CDR (cdr_cdrtot)       CN + AD        [weakest]
# Ranking criteria: pain effects surviving BH-FDR, model fit, interpretability.
# Run CELL 0 (setup) first. Every cell checks for negative variances: if one is printed, the solution is
# invalid (do not report it) - refit or simplify the model.
# =============================================================================

#%%
# =============================================================================
# RANK 1 - MAIN MODEL
# TITLE: Two-part SEM — one latent SDH factor -> parallel mediators
#        (CDR latent, affective latent, NPI) -> chronic pain (CN + AD) [BH-FDR]
# -----------------------------------------------------------------------------
# What it does:
#   SDH: one latent factor (10 indices, higher = worse; residual correlation
#        eventos_traumaticos ~~ experiencias_infancia).
#   Parallel mediators (residuals allowed to correlate):
#     COG = latent CDR (6 standard boxes; replaces AD dummy)
#     AFF = latent affective symptoms (gds_total depression, gad_total anxiety)
#     npi_total = NPI, observed (does not fit in AFF: loads 0.89 on a joint
#                 factor that correlates 0.73 with CDR; joint-factor CFI 0.886)
#   Covariates: sex, age on SDH, every mediator and every outcome.
#     Part 1: -> chronic pain presence (CP_1), N = 721.
#     Part 2: -> painful sites, frequency, intensity, only with pain, N = 240.
#   Direct, indirect (a x b, per mediator) and total effects; percentile
#   bootstrap CIs; bootstrap p-values BH-FDR corrected across both parts.
# Data prep: 85 participants with no SDH answers set to NA; FTD excluded;
#   complete cases; continuous variables z-scored.
# Key results (Dec 2026, B = 1000), surviving FDR:
#   SDH -> CDR 0.24, -> affective 0.39, -> NPI 0.30.
#   Intensity: total 0.21 (p_FDR .014); indirect via affective 0.092 (.029)
#     = ~43% of the total; direct 0.14 n.s.
#   Presence: indirect via CDR -0.056 and via NPI +0.056 (both .008) cancel;
#     direct and total n.s.  Sites, frequency: n.s.
#   Fit: Part 1 CFI = 0.920, RMSEA = 0.068; Part 2 CFI = 0.895, RMSEA = 0.073.
#   Expected chi2 (recoded): Part 1 = 826.25, Part 2 = 502.85.
# =============================================================================
import numpy as np, pandas as pd, semopy
if "load_data" not in globals(): raise SystemExit("Run CELL 0 (setup) first")

# data: December centralized file, read by load_data() (CELL 0)
B_BOOT = 1000

def boot_p(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; B = len(x)
    return min(1.0, 2 * min((np.sum(x <= 0) + 1) / (B + 1), (np.sum(x >= 0) + 1) / (B + 1)))

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(r, 1); return out

def check_variances(m):
    e = m.inspect(); v = e[(e["op"] == "~~") & (e["lval"] == e["rval"])]
    neg = v[v["Estimate"].astype(float) < 0]
    print("variance check:", "OK" if neg.empty else f"NEGATIVE variances -> invalid solution:\n{neg}")

df = load_data()
sdh = ["acceso_salud","alimentacion","bienes","dinero","educacion","eventos_traumaticos",
       "experiencias_infancia","NSE_subjetivo","trabajo_infancia","relaciones"]
boxes = ["cdr_memory","cdr_orient","cdr_prblm","cdr_cmnaff","cdr_hobby","cdr_care"]
sym = ["gds_total","gad_total","npi_total"]
cov2 = ["female","age"]
pain3 = ["Total_painfull_sites","CP_Frequency","CP_Intensity"]
meds = {"COG": "CDR", "AFF": "affective", "npi_total": "NPI"}

sin_datos = df[["msoc_ladder_0","msoc_ladder_35","msoc_ladder_rec","msoc_bas","msoc_fin_0"]].isna().all(axis=1)
df.loc[sin_datos, sdh] = np.nan
df = df[df["clinical_diagnosis"].isin(["CN","AD"])].copy()
df["female"] = (df["Sex_1F_2M"] == 1).astype(float).where(df["Sex_1F_2M"].notna())
df["age"] = df["demo_age"]
df["CP_Frequency"] = df["CP_Frequency"].map({2: 1, 3: 2, 4: 3, 1: 4})   # higher = more often; daily = 4
cc = df.dropna(subset=sdh + cov2 + boxes + sym)
print("complete SDH + covariates + CDR + symptoms:", len(cc))       # expected 730
zs = lambda s: (s - s.mean()) / s.std()

def model_text(outcomes):
    t  = "SDH =~ " + " + ".join(sdh) + "\n"
    t += "COG =~ " + " + ".join(boxes) + "\n"
    t += "AFF =~ gds_total + gad_total\n"
    t += "eventos_traumaticos ~~ experiencias_infancia\n"
    t += "SDH ~ " + " + ".join(cov2) + "\n"
    for mm in meds:                                              # a paths
        t += f"{mm} ~ SDH + " + " + ".join(cov2) + "\n"
    t += "COG ~~ AFF\nCOG ~~ npi_total\nAFF ~~ npi_total\n"     # mediator residuals
    for y in outcomes:                                           # direct and b paths
        t += f"{y} ~ SDH + COG + AFF + npi_total + " + " + ".join(cov2) + "\n"
    for i, a in enumerate(outcomes):
        for b in outcomes[i+1:]:
            t += f"{a} ~~ {b}\n"
    return t

def prep(data, outcomes):
    d = data.dropna(subset=sdh + boxes + sym + cov2 + outcomes).copy()
    cols = sdh + boxes + sym + outcomes + ["age"]
    d[cols] = d[cols].apply(zs)
    return d

def fit(d, outcomes):
    m = semopy.Model(model_text(outcomes)); m.fit(d); return m

def effects(m, outcomes):
    e = m.inspect(std_est=True); e = e[e["op"] == "~"]
    g = lambda l, r: e[(e["lval"] == l) & (e["rval"] == r)]["Est. Std"].iloc[0]
    a = {mm: g(mm, "SDH") for mm in meds}
    out = {f"a: {lab} ~ SDH": a[mm] for mm, lab in meds.items()}
    for y in outcomes:
        c = g(y, "SDH"); out[f"{y}: direct"] = c; tot = c
        for mm, lab in meds.items():
            b = g(y, mm); out[f"{y}: b {lab}"] = b
            out[f"{y}: indirect via {lab}"] = a[mm] * b; tot += a[mm] * b
        out[f"{y}: total"] = tot
    return out

results = []; fits = []
for name, outs, data in [("PART 1", ["CP_1"], cc), ("PART 2", pain3, cc[cc["CP_1"] == 1])]:
    d = prep(data, outs); m = fit(d, outs)
    print(f"\n=== {name} ===  N =", len(d))
    st = semopy.calc_stats(m); print(st[["chi2","DoF","CFI","RMSEA"]].round(3).to_string())
    fits.append({"part": name, "N": len(d), **{k: float(st[k].iloc[0]) for k in ["chi2","DoF","CFI","RMSEA"]}})
    check_variances(m)
    point = effects(m, outs)
    rng = np.random.default_rng(11); rows = []; failed = 0
    for _ in range(B_BOOT):
        try: rows.append(effects(fit(d.iloc[rng.integers(0, len(d), len(d))], outs), outs))
        except Exception: failed += 1
    print(f"bootstrap: {len(rows)} of {B_BOOT} resamples succeeded ({failed} failed)")
    bt = pd.DataFrame(rows)
    for k, v in point.items():
        results.append(dict(part=name, effect=k, estimate=v, ci_low=bt[k].quantile(.025),
                            ci_high=bt[k].quantile(.975), p_boot=boot_p(bt[k])))

res = pd.DataFrame(results); res["p_FDR"] = bh(res["p_boot"])
res["sig_FDR"] = np.where(res["p_FDR"] < .05, "*", "")
print(f"\n=== ALL EFFECTS, BH-FDR across {len(res)} tests ===")
print(res.round(3).to_string(index=False))
save_outputs(res, fits, OUTDIR, "rank1_parallel_CN_AD", "Rank 1 — SDH → CDR, affective, NPI → pain (CN + AD)", "")

#%%
# =============================================================================
# RANK 2 - ROBUSTNESS (all dementias)
# TITLE: Two-part SEM — one latent SDH factor -> parallel mediators
#        (CDR latent, affective latent, NPI) -> chronic pain (CN + AD + FTD) [BH-FDR]
# -----------------------------------------------------------------------------
# What it does:
#   Same model as Rank 1, on CN + AD + FTD, with an FTD dummy as covariate
#   (CDR carries dementia severity; the dummy carries dementia type).
#   AFM (mostly cognitively normal relatives, CDR = 0) and "Other" (n = 4)
#   are excluded. Covariates: sex, age, FTD on SDH, mediators and outcomes.
#     Part 1: presence (CP_1), N = 842.  Part 2: with pain, N = 271.
# Data prep: as Rank 1, but FTD included (deliberate departure from the
#   project convention of excluding FTD).
# Key results (Dec 2026, B = 1000), surviving FDR:
#   SDH -> CDR 0.23, -> affective 0.36, -> NPI 0.27.
#   Intensity: total 0.21 (p_FDR .018); indirect via affective 0.080 (.013).
#   Presence: indirect via CDR -0.051 and via NPI +0.044 (both .008);
#     total 0.083 borderline (p_FDR .079).
#   Frequency and sites: n.s. (the NPI -> frequency path seen with the old
#     frequency coding disappears after recoding: 0.030, p_FDR .38).
#   FTD (vs others with the same SDH): more CDR 0.29, affective 0.24, NPI 0.33;
#     no direct pain difference.
#   Fit: Part 1 CFI = 0.912, RMSEA = 0.068; Part 2 CFI = 0.880, RMSEA = 0.075.
#   Expected chi2 (recoded): Part 1 = 1004.37, Part 2 = 592.34.
#   NOTE: a first fit of Part 1 converged to an invalid solution (negative
#   variances); check the variance-check line before trusting the output.
# =============================================================================
import numpy as np, pandas as pd, semopy
if "load_data" not in globals(): raise SystemExit("Run CELL 0 (setup) first")

# data: December centralized file, read by load_data() (CELL 0)
B_BOOT = 1000

def boot_p(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; B = len(x)
    return min(1.0, 2 * min((np.sum(x <= 0) + 1) / (B + 1), (np.sum(x >= 0) + 1) / (B + 1)))

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(r, 1); return out

def check_variances(m):
    e = m.inspect(); v = e[(e["op"] == "~~") & (e["lval"] == e["rval"])]
    neg = v[v["Estimate"].astype(float) < 0]
    print("variance check:", "OK" if neg.empty else f"NEGATIVE variances -> invalid solution:\n{neg}")

df = load_data()
sdh = ["acceso_salud","alimentacion","bienes","dinero","educacion","eventos_traumaticos",
       "experiencias_infancia","NSE_subjetivo","trabajo_infancia","relaciones"]
boxes = ["cdr_memory","cdr_orient","cdr_prblm","cdr_cmnaff","cdr_hobby","cdr_care"]
sym = ["gds_total","gad_total","npi_total"]
cov2 = ["female","age","FTD"]
pain3 = ["Total_painfull_sites","CP_Frequency","CP_Intensity"]
meds = {"COG": "CDR", "AFF": "affective", "npi_total": "NPI"}

sin_datos = df[["msoc_ladder_0","msoc_ladder_35","msoc_ladder_rec","msoc_bas","msoc_fin_0"]].isna().all(axis=1)
df.loc[sin_datos, sdh] = np.nan
df = df[df["clinical_diagnosis"].isin(["CN","AD","FTD"])].copy()
df["FTD"] = (df["clinical_diagnosis"] == "FTD").astype(float)
df["female"] = (df["Sex_1F_2M"] == 1).astype(float).where(df["Sex_1F_2M"].notna())
df["age"] = df["demo_age"]
df["CP_Frequency"] = df["CP_Frequency"].map({2: 1, 3: 2, 4: 3, 1: 4})   # higher = more often; daily = 4
cc = df.dropna(subset=sdh + cov2 + boxes + sym)
print("complete SDH + covariates + CDR + symptoms:", len(cc))       # expected 852
zs = lambda s: (s - s.mean()) / s.std()

def model_text(outcomes):
    t  = "SDH =~ " + " + ".join(sdh) + "\n"
    t += "COG =~ " + " + ".join(boxes) + "\n"
    t += "AFF =~ gds_total + gad_total\n"
    t += "eventos_traumaticos ~~ experiencias_infancia\n"
    t += "SDH ~ " + " + ".join(cov2) + "\n"
    for mm in meds:                                              # a paths
        t += f"{mm} ~ SDH + " + " + ".join(cov2) + "\n"
    t += "COG ~~ AFF\nCOG ~~ npi_total\nAFF ~~ npi_total\n"     # mediator residuals
    for y in outcomes:                                           # direct and b paths
        t += f"{y} ~ SDH + COG + AFF + npi_total + " + " + ".join(cov2) + "\n"
    for i, a in enumerate(outcomes):
        for b in outcomes[i+1:]:
            t += f"{a} ~~ {b}\n"
    return t

def prep(data, outcomes):
    d = data.dropna(subset=sdh + boxes + sym + cov2 + outcomes).copy()
    cols = sdh + boxes + sym + outcomes + ["age"]                # FTD and female stay 0/1
    d[cols] = d[cols].apply(zs)
    return d

def fit(d, outcomes):
    m = semopy.Model(model_text(outcomes)); m.fit(d); return m

def effects(m, outcomes):
    e = m.inspect(std_est=True); e = e[e["op"] == "~"]
    g = lambda l, r: e[(e["lval"] == l) & (e["rval"] == r)]["Est. Std"].iloc[0]
    a = {mm: g(mm, "SDH") for mm in meds}
    out = {f"a: {lab} ~ SDH": a[mm] for mm, lab in meds.items()}
    for y in outcomes:
        c = g(y, "SDH"); out[f"{y}: direct"] = c; tot = c
        for mm, lab in meds.items():
            b = g(y, mm); out[f"{y}: b {lab}"] = b
            out[f"{y}: indirect via {lab}"] = a[mm] * b; tot += a[mm] * b
        out[f"{y}: total"] = tot
    return out

results = []; fits = []
for name, outs, data in [("PART 1", ["CP_1"], cc), ("PART 2", pain3, cc[cc["CP_1"] == 1])]:
    d = prep(data, outs); m = fit(d, outs)
    print(f"\n=== {name} ===  N =", len(d))
    st = semopy.calc_stats(m); print(st[["chi2","DoF","CFI","RMSEA"]].round(3).to_string())
    fits.append({"part": name, "N": len(d), **{k: float(st[k].iloc[0]) for k in ["chi2","DoF","CFI","RMSEA"]}})
    check_variances(m)
    point = effects(m, outs)
    rng = np.random.default_rng(11); rows = []; failed = 0
    for _ in range(B_BOOT):
        try: rows.append(effects(fit(d.iloc[rng.integers(0, len(d), len(d))], outs), outs))
        except Exception: failed += 1
    print(f"bootstrap: {len(rows)} of {B_BOOT} resamples succeeded ({failed} failed)")
    bt = pd.DataFrame(rows)
    for k, v in point.items():
        results.append(dict(part=name, effect=k, estimate=v, ci_low=bt[k].quantile(.025),
                            ci_high=bt[k].quantile(.975), p_boot=boot_p(bt[k])))

res = pd.DataFrame(results); res["p_FDR"] = bh(res["p_boot"])
res["sig_FDR"] = np.where(res["p_FDR"] < .05, "*", "")
print(f"\n=== ALL EFFECTS, BH-FDR across {len(res)} tests ===")
print(res.round(3).to_string(index=False))
save_outputs(res, fits, OUTDIR, "rank2_parallel_CN_AD_FTD", "Rank 2 — SDH → CDR, affective, NPI → pain (CN + AD + FTD)", "")

#%%
# =============================================================================
# RANK 3 - BASELINE
# TITLE: Two-part SEM — one latent SDH factor -> cognitive decline (CDR, latent)
#        -> chronic pain outcomes (CN + AD)   [with BH-FDR]
# -----------------------------------------------------------------------------
# What it does:
#   One latent "SDH" factor (10 indices, higher = worse; residual correlation
#   between traumatic events and childhood experiences).
#   COG: latent cognitive decline from the 6 standard CDR boxes (replaces the
#        AD dummy; CDR = 0 for all CN). COG mediates SDH -> pain.
#   Covariates: sex, age (on SDH, COG and every outcome).
#     Part 1: -> chronic pain presence (CP_1), N = 723.
#     Part 2: -> painful sites, frequency, intensity, only with pain, N = 240.
#   Direct, indirect (a x b) and total effects; percentile bootstrap CIs;
#   bootstrap p-values corrected by Benjamini-Hochberg FDR within this model
#   (Part 1 + Part 2 pooled; covariate paths excluded).
# Data prep: 85 participants with no SDH answers set to NA; FTD excluded;
#   complete cases; continuous variables z-scored.
# Key results (Dec 2026, B = 1000), surviving FDR:
#   Presence: direct 0.115 (p_FDR = .046), indirect -0.029 (p_FDR = .022).
#   Intensity: direct 0.19 (p_FDR = .046), total 0.21 (p_FDR = .022).
#   Fit: Part 1 CFI = 0.917, RMSEA = 0.075; Part 2 CFI = 0.897, RMSEA = 0.078.
#   Expected chi2: Part 1 = 731.87, Part 2 = 423.05.
#   (Part 2 chi2 from before the frequency recoding; Part 1 unchanged.)
# =============================================================================
import numpy as np, pandas as pd, semopy
if "load_data" not in globals(): raise SystemExit("Run CELL 0 (setup) first")

# data: December centralized file, read by load_data() (CELL 0)
B_BOOT = 1000                # bootstrap resamples (200 for a quick test; 1000+ for FDR)

def boot_p(x):
    """Two-sided bootstrap p-value: share of resamples on the other side of 0."""
    x = np.asarray(x, float); x = x[~np.isnan(x)]; B = len(x)
    return min(1.0, 2 * min((np.sum(x <= 0) + 1) / (B + 1), (np.sum(x >= 0) + 1) / (B + 1)))

def bh(p):
    """Benjamini-Hochberg FDR-adjusted p-values."""
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(r, 1); return out

def check_variances(m):
    e = m.inspect(); v = e[(e["op"] == "~~") & (e["lval"] == e["rval"])]
    neg = v[v["Estimate"].astype(float) < 0]
    print("variance check:", "OK" if neg.empty else f"NEGATIVE variances -> invalid solution:\n{neg}")

df = load_data()
sdh = ["acceso_salud","alimentacion","bienes","dinero","educacion","eventos_traumaticos",
       "experiencias_infancia","NSE_subjetivo","trabajo_infancia","relaciones"]
boxes = ["cdr_memory","cdr_orient","cdr_prblm","cdr_cmnaff","cdr_hobby","cdr_care"]
cov2 = ["female","age"]                       # AD dummy removed: CDR replaces it
pain3 = ["Total_painfull_sites","CP_Frequency","CP_Intensity"]

sin_datos = df[["msoc_ladder_0","msoc_ladder_35","msoc_ladder_rec","msoc_bas","msoc_fin_0"]].isna().all(axis=1)
df.loc[sin_datos, sdh] = np.nan
df = df[df["clinical_diagnosis"].isin(["CN","AD"])].copy()
df["female"] = (df["Sex_1F_2M"] == 1).astype(float).where(df["Sex_1F_2M"].notna())
df["age"] = df["demo_age"]
df["CP_Frequency"] = df["CP_Frequency"].map({2: 1, 3: 2, 4: 3, 1: 4})   # higher = more often; daily = 4
cc = df.dropna(subset=sdh + cov2 + boxes)
print("complete SDH + covariates + CDR:", len(cc))          # expected 733
zs = lambda s: (s - s.mean()) / s.std()

def model_text(outcomes):
    t  = "SDH =~ " + " + ".join(sdh) + "\n"
    t += "COG =~ " + " + ".join(boxes) + "\n"
    t += "eventos_traumaticos ~~ experiencias_infancia\n"
    t += "SDH ~ female + age\n"
    t += "COG ~ SDH + female + age\n"                       # a path
    for y in outcomes:
        t += f"{y} ~ SDH + COG + female + age\n"             # c' (direct) and b paths
    for i, a in enumerate(outcomes):
        for b in outcomes[i+1:]:
            t += f"{a} ~~ {b}\n"
    return t

def prep(data, outcomes):
    d = data.dropna(subset=sdh + boxes + cov2 + outcomes).copy()
    cols = sdh + boxes + outcomes + ["age"]
    d[cols] = d[cols].apply(zs)
    return d

def fit(d, outcomes):
    m = semopy.Model(model_text(outcomes)); m.fit(d); return m

def effects(m, outcomes):
    e = m.inspect(std_est=True); e = e[e["op"] == "~"]
    g = lambda l, r: e[(e["lval"] == l) & (e["rval"] == r)]["Est. Std"].iloc[0]
    a = g("COG", "SDH"); out = {"a (COG~SDH)": a}
    for y in outcomes:
        b, c = g(y, "COG"), g(y, "SDH")
        out.update({f"{y}: b": b, f"{y}: direct": c, f"{y}: indirect": a*b, f"{y}: total": c + a*b})
    return out

results = []; fits = []
for name, outs, data in [("PART 1", ["CP_1"], cc), ("PART 2", pain3, cc[cc["CP_1"] == 1])]:
    d = prep(data, outs); m = fit(d, outs)
    print(f"\n=== {name} ===  N =", len(d))
    st = semopy.calc_stats(m); print(st[["chi2","DoF","CFI","RMSEA"]].round(3).to_string())
    fits.append({"part": name, "N": len(d), **{k: float(st[k].iloc[0]) for k in ["chi2","DoF","CFI","RMSEA"]}})
    check_variances(m)
    point = effects(m, outs)
    rng = np.random.default_rng(11); rows = []; failed = 0
    for _ in range(B_BOOT):
        try: rows.append(effects(fit(d.iloc[rng.integers(0, len(d), len(d))], outs), outs))
        except Exception: failed += 1
    print(f"bootstrap: {len(rows)} of {B_BOOT} resamples succeeded ({failed} failed)")
    bt = pd.DataFrame(rows)
    for k, v in point.items():
        results.append(dict(part=name, effect=k, estimate=v, ci_low=bt[k].quantile(.025),
                            ci_high=bt[k].quantile(.975), p_boot=boot_p(bt[k])))

res = pd.DataFrame(results); res["p_FDR"] = bh(res["p_boot"])
res["sig_FDR"] = np.where(res["p_FDR"] < .05, "*", "")
print(f"\n=== ALL EFFECTS, BH-FDR across {len(res)} tests ===")
print(res.round(3).to_string(index=False))
save_outputs(res, fits, OUTDIR, "rank3_SDH_CDR", "Rank 3 — SDH → latent CDR → pain (CN + AD)", "")

#%%
# =============================================================================
# RANK 4 - THESIS-STYLE (profiles)
# TITLE: LPA SDH profiles (K = 2) -> cognitive decline (CDR, latent)
#        -> chronic pain outcomes (CN + AD)   [two-part SEM, BH-FDR]
# -----------------------------------------------------------------------------
# What it does:
#   Step 1 - LPA: Gaussian mixture (diagonal covariances = LPA) on the 10
#     z-scored SDH indices, K = 2, variance floor (reg_covar = 0.1) to stop
#     profiles forming around values stuck at 0/1. Modal assignment:
#     "disadvantaged" (n = 246, worse on 9/10 SDH) vs "advantaged" (n = 496).
#     K chosen by BIC/entropy/interpretability (K = 4 only split by child labour).
#   Step 2 - two-part SEM: profile (1 = disadvantaged) -> COG (latent CDR,
#     6 boxes) -> pain. Covariates: sex, age on COG and every outcome.
#     Part 1: presence (CP_1), N = 723. Part 2: sites, frequency, intensity,
#     only with pain, N = 240.
#   Effects are y-standardized (difference between profiles in SD units of
#   the outcome; b paths fully standardized) - NOT comparable to the betas of
#   Ranks 1-3 (multiply by ~0.48 to get a full beta).
#   Percentile bootstrap CIs; bootstrap p-values BH-FDR corrected.
# Data prep: 85 participants with no SDH answers set to NA; FTD excluded;
#   complete cases; continuous variables z-scored.
# Key results (Dec 2026, B = 1000):
#   Fit: Part 1 CFI = 0.976, RMSEA = 0.080; Part 2 CFI = 0.973, RMSEA = 0.073.
#   Surviving FDR: profile -> CDR 0.33; painful sites direct 0.37, total 0.35.
#   Borderline (p_FDR .07-.08): intensity total 0.33; presence indirect -0.033.
#   Limitation: profile assignment fixed (classification uncertainty ignored;
#   mean posterior 0.97).
# =============================================================================
import numpy as np, pandas as pd, semopy
if "load_data" not in globals(): raise SystemExit("Run CELL 0 (setup) first")
from sklearn.mixture import GaussianMixture

# data: December centralized file, read by load_data() (CELL 0)
B_BOOT = 1000

def boot_p(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; B = len(x)
    return min(1.0, 2 * min((np.sum(x <= 0) + 1) / (B + 1), (np.sum(x >= 0) + 1) / (B + 1)))

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(r, 1); return out

def check_variances(m):
    e = m.inspect(); v = e[(e["op"] == "~~") & (e["lval"] == e["rval"])]
    neg = v[v["Estimate"].astype(float) < 0]
    print("variance check:", "OK" if neg.empty else f"NEGATIVE variances -> invalid solution:\n{neg}")

df = load_data()
sdh = ["acceso_salud","alimentacion","bienes","dinero","educacion","eventos_traumaticos",
       "experiencias_infancia","NSE_subjetivo","trabajo_infancia","relaciones"]
boxes = ["cdr_memory","cdr_orient","cdr_prblm","cdr_cmnaff","cdr_hobby","cdr_care"]
cov2 = ["female","age"]
pain3 = ["Total_painfull_sites","CP_Frequency","CP_Intensity"]
X = "profile_disadv"

sin_datos = df[["msoc_ladder_0","msoc_ladder_35","msoc_ladder_rec","msoc_bas","msoc_fin_0"]].isna().all(axis=1)
df.loc[sin_datos, sdh] = np.nan
df = df[df["clinical_diagnosis"].isin(["CN","AD"])].copy()
df["female"] = (df["Sex_1F_2M"] == 1).astype(float).where(df["Sex_1F_2M"].notna())
df["age"] = df["demo_age"]
df["CP_Frequency"] = df["CP_Frequency"].map({2: 1, 3: 2, 4: 3, 1: 4})   # higher = more often; daily = 4

# ---- Step 1: LPA scan and K = 2 profiles
s = df.dropna(subset=sdh)
Z = ((s[sdh] - s[sdh].mean()) / s[sdh].std()).values
for k in range(1, 7):
    gk = GaussianMixture(k, covariance_type="diag", n_init=30, random_state=1, reg_covar=0.1).fit(Z)
    pr = gk.predict_proba(Z)
    ent = 1.0 if k == 1 else 1 + np.sum(pr * np.log(np.clip(pr, 1e-12, 1))) / (len(Z) * np.log(k))
    print(f"K={k}  BIC={gk.bic(Z):.1f}  entropy={ent:.3f}  smallest={np.bincount(pr.argmax(1), minlength=k).min()/len(Z):.3f}")
g = GaussianMixture(2, covariance_type="diag", n_init=30, random_state=1, reg_covar=0.1).fit(Z)
lab = g.predict(Z); disadv = int(np.argmax(g.means_.sum(axis=1)))     # profile with worse SDH
df.loc[s.index, X] = (lab == disadv).astype(float)
print("\nProfile means (z, higher = worse):\n",
      pd.DataFrame(Z, columns=sdh).groupby(lab == disadv).mean().T.rename(columns={False: "advantaged", True: "disadvantaged"}).round(2))
print("profile sizes:", df[X].value_counts().to_dict())               # expected {0: 496, 1: 246}

# ---- Step 2: two-part SEM
cc = df.dropna(subset=[X] + cov2 + boxes)
print("complete profile + covariates + CDR:", len(cc))                 # expected 733
zs = lambda v: (v - v.mean()) / v.std()

def model_text(outcomes):
    t  = "COG =~ " + " + ".join(boxes) + "\n"
    t += f"COG ~ {X} + female + age\n"                          # a path
    for y in outcomes:
        t += f"{y} ~ {X} + COG + female + age\n"                 # direct and b paths
    for i, a in enumerate(outcomes):
        for b in outcomes[i+1:]:
            t += f"{a} ~~ {b}\n"
    return t

def prep(data, outcomes):
    d = data.dropna(subset=[X] + boxes + cov2 + outcomes).copy()
    cols = boxes + outcomes + ["age"]
    d[cols] = d[cols].apply(zs)
    return d

def fit(d, outcomes):
    m = semopy.Model(model_text(outcomes)); m.fit(d); return m

def effects(m, d, outcomes):
    e = m.inspect(std_est=True); e = e[e["op"] == "~"]
    g_ = lambda l, r: e[(e["lval"] == l) & (e["rval"] == r)]["Est. Std"].iloc[0]
    sdx = d[X].std(ddof=0)                     # y-standardize paths from the 0/1 profile
    a = g_("COG", X) / sdx; out = {"a (CDR ~ profile)": a}
    for y in outcomes:
        b = g_(y, "COG"); c = g_(y, X) / sdx
        out.update({f"{y}: CDR b": b, f"{y}: direct": c, f"{y}: indirect": a*b, f"{y}: total": c + a*b})
    return out

results = []; fits = []
for name, outs, data in [("PART 1", ["CP_1"], cc), ("PART 2", pain3, cc[cc["CP_1"] == 1])]:
    d = prep(data, outs); m = fit(d, outs)
    print(f"\n=== {name} ===  N =", len(d), "| disadvantaged:", int(d[X].sum()))
    st = semopy.calc_stats(m); print(st[["chi2","DoF","CFI","RMSEA"]].round(3).to_string())
    fits.append({"part": name, "N": len(d), **{k: float(st[k].iloc[0]) for k in ["chi2","DoF","CFI","RMSEA"]}})
    check_variances(m)
    point = effects(m, d, outs)
    rng = np.random.default_rng(11); rows = []; failed = 0
    for _ in range(B_BOOT):
        db = d.iloc[rng.integers(0, len(d), len(d))]
        try: rows.append(effects(fit(db, outs), db, outs))
        except Exception: failed += 1
    print(f"bootstrap: {len(rows)} of {B_BOOT} resamples succeeded ({failed} failed)")
    bt = pd.DataFrame(rows)
    for k, v in point.items():
        results.append(dict(part=name, effect=k, estimate=v, ci_low=bt[k].quantile(.025),
                            ci_high=bt[k].quantile(.975), p_boot=boot_p(bt[k])))

res = pd.DataFrame(results); res["p_FDR"] = bh(res["p_boot"])
res["sig_FDR"] = np.where(res["p_FDR"] < .05, "*", "")
print(f"\n=== ALL EFFECTS, BH-FDR across {len(res)} tests ===")
print(res.round(3).to_string(index=False))
save_outputs(res, fits, OUTDIR, "rank4_LPA_profiles", "Rank 4 — LPA profile (disadvantaged vs advantaged) → CDR → pain", "Profile effects are group differences in SD units, not betas.")

#%%
# =============================================================================
# RANK 5 - EXPLORATORY
# TITLE: Two-part SEM — Material vs Psychosocial SDH -> cognitive decline (CDR)
#        -> chronic pain outcomes (CN + AD)   [with BH-FDR]
# -----------------------------------------------------------------------------
# What it does:
#   Two correlated latent SDH factors (higher = worse):
#     MAT (material): acceso_salud, alimentacion, bienes, dinero, educacion,
#                     NSE_subjetivo, trabajo_infancia
#     PSY (psychosocial): eventos_traumaticos, experiencias_infancia, relaciones
#   COG: latent cognitive decline from the 6 standard CDR boxes (replaces the
#        AD dummy; CDR = 0 for all CN). COG mediates SDH -> pain.
#   Covariates: sex, age (on MAT, PSY, COG and every outcome).
#     Part 1: -> chronic pain presence (CP_1), N = 723.
#     Part 2: -> painful sites, frequency, intensity, only with pain, N = 240.
#   Direct, indirect (a x b) and total effects per factor; percentile
#   bootstrap CIs; bootstrap p-values corrected by BH-FDR within this model.
# Data prep: as above.
# Key results (Dec 2026, B = 1000):
#   Fit: Part 1 CFI = 0.928, RMSEA = 0.071; Part 2 CFI = 0.911, RMSEA = 0.074.
#   Uncorrected: MAT -> intensity total 0.27 [0.07, 0.53]; CDR masks presence.
#   After FDR: only SDH -> CDR paths survive; no pain effect survives.
#   Does NOT replicate the thesis (psychosocial > material).
#   Expected chi2: Part 1 = 646.13, Part 2 = 382.14.
#   (Part 2 chi2 from before the frequency recoding; Part 1 unchanged.)
# =============================================================================
import numpy as np, pandas as pd, semopy
if "load_data" not in globals(): raise SystemExit("Run CELL 0 (setup) first")

# data: December centralized file, read by load_data() (CELL 0)
B_BOOT = 1000

def boot_p(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; B = len(x)
    return min(1.0, 2 * min((np.sum(x <= 0) + 1) / (B + 1), (np.sum(x >= 0) + 1) / (B + 1)))

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(r, 1); return out

def check_variances(m):
    e = m.inspect(); v = e[(e["op"] == "~~") & (e["lval"] == e["rval"])]
    neg = v[v["Estimate"].astype(float) < 0]
    print("variance check:", "OK" if neg.empty else f"NEGATIVE variances -> invalid solution:\n{neg}")

df = load_data()
mat = ["acceso_salud","alimentacion","bienes","dinero","educacion","NSE_subjetivo","trabajo_infancia"]
psy = ["eventos_traumaticos","experiencias_infancia","relaciones"]
sdh = mat + psy
boxes = ["cdr_memory","cdr_orient","cdr_prblm","cdr_cmnaff","cdr_hobby","cdr_care"]
cov2 = ["female","age"]
pain3 = ["Total_painfull_sites","CP_Frequency","CP_Intensity"]

sin_datos = df[["msoc_ladder_0","msoc_ladder_35","msoc_ladder_rec","msoc_bas","msoc_fin_0"]].isna().all(axis=1)
df.loc[sin_datos, sdh] = np.nan
df = df[df["clinical_diagnosis"].isin(["CN","AD"])].copy()
df["female"] = (df["Sex_1F_2M"] == 1).astype(float).where(df["Sex_1F_2M"].notna())
df["age"] = df["demo_age"]
df["CP_Frequency"] = df["CP_Frequency"].map({2: 1, 3: 2, 4: 3, 1: 4})   # higher = more often; daily = 4
cc = df.dropna(subset=sdh + cov2 + boxes)
print("complete SDH + covariates + CDR:", len(cc))          # expected 733
zs = lambda s: (s - s.mean()) / s.std()

def model_text(outcomes):
    t  = "MAT =~ " + " + ".join(mat) + "\n"
    t += "PSY =~ " + " + ".join(psy) + "\n"
    t += "COG =~ " + " + ".join(boxes) + "\n"
    t += "MAT ~~ PSY\n"
    t += "MAT ~ female + age\nPSY ~ female + age\n"
    t += "COG ~ MAT + PSY + female + age\n"                 # a paths
    for y in outcomes:
        t += f"{y} ~ MAT + PSY + COG + female + age\n"       # direct and b paths
    for i, a in enumerate(outcomes):
        for b in outcomes[i+1:]:
            t += f"{a} ~~ {b}\n"
    return t

def prep(data, outcomes):
    d = data.dropna(subset=sdh + boxes + cov2 + outcomes).copy()
    cols = sdh + boxes + outcomes + ["age"]
    d[cols] = d[cols].apply(zs)
    return d

def fit(d, outcomes):
    m = semopy.Model(model_text(outcomes)); m.fit(d); return m

def effects(m, outcomes):
    e = m.inspect(std_est=True); e = e[e["op"] == "~"]
    g = lambda l, r: e[(e["lval"] == l) & (e["rval"] == r)]["Est. Std"].iloc[0]
    out = {f"{f} a (COG~{f})": g("COG", f) for f in ["MAT", "PSY"]}   # a paths, once
    for y in outcomes:
        b = g(y, "COG"); out[f"{y}: COG b"] = b
        for f in ["MAT", "PSY"]:
            a, c = g("COG", f), g(y, f)
            out.update({f"{y}: {f} direct": c, f"{y}: {f} indirect": a*b, f"{y}: {f} total": c + a*b})
    return out

results = []; fits = []
for name, outs, data in [("PART 1", ["CP_1"], cc), ("PART 2", pain3, cc[cc["CP_1"] == 1])]:
    d = prep(data, outs); m = fit(d, outs)
    print(f"\n=== {name} ===  N =", len(d))
    st = semopy.calc_stats(m); print(st[["chi2","DoF","CFI","RMSEA"]].round(3).to_string())
    fits.append({"part": name, "N": len(d), **{k: float(st[k].iloc[0]) for k in ["chi2","DoF","CFI","RMSEA"]}})
    check_variances(m)
    point = effects(m, outs)
    rng = np.random.default_rng(11); rows = []; failed = 0
    for _ in range(B_BOOT):
        try: rows.append(effects(fit(d.iloc[rng.integers(0, len(d), len(d))], outs), outs))
        except Exception: failed += 1
    print(f"bootstrap: {len(rows)} of {B_BOOT} resamples succeeded ({failed} failed)")
    bt = pd.DataFrame(rows)
    for k, v in point.items():
        results.append(dict(part=name, effect=k, estimate=v, ci_low=bt[k].quantile(.025),
                            ci_high=bt[k].quantile(.975), p_boot=boot_p(bt[k])))

res = pd.DataFrame(results); res["p_FDR"] = bh(res["p_boot"])
res["sig_FDR"] = np.where(res["p_FDR"] < .05, "*", "")
print(f"\n=== ALL EFFECTS, BH-FDR across {len(res)} tests ===")
print(res.round(3).to_string(index=False))
save_outputs(res, fits, OUTDIR, "rank5_MAT_PSY_CDRlatent", "Rank 5 — Material / psychosocial SDH → latent CDR → pain", "")

#%%
# =============================================================================
# RANK 6 - WEAKEST
# TITLE: Two-part SEM — Material vs Psychosocial SDH -> global CDR (cdr_cdrtot)
#        -> chronic pain outcomes (CN + AD)  [simple-mediator version, BH-FDR]
# -----------------------------------------------------------------------------
# What it does:
#   Same two SDH factors as Rank 5. Mediator: observed global CDR score
#   (cdr_cdrtot: 0, 0.5, 1, 2; 0 for all CN), replacing the AD dummy.
#   Covariates: sex, age on every path.
#     Part 1: -> chronic pain presence (CP_1), N = 723.
#     Part 2: -> painful sites, frequency, intensity, only with pain, N = 240.
#   Direct, indirect (a x b) and total effects per factor; percentile
#   bootstrap CIs; bootstrap p-values corrected by BH-FDR within this model.
# Data prep: as above.
# Key results (Dec 2026, B = 1000):
#   Uncorrected: MAT -> intensity direct 0.27 [0.02, 0.65], total 0.27
#   [0.07, 0.53]; CDR -> presence b = -0.09 [-0.18, -0.004].
#   After FDR: only SDH -> CDR paths survive; no pain effect survives.
#   Fit: Part 1 CFI = 0.785, RMSEA = 0.086; Part 2 CFI = 0.739, RMSEA = 0.093.
#   Expected chi2: Part 1 = 415.32, Part 2 = 251.42.
#   (Part 2 chi2 from before the frequency recoding; Part 1 unchanged.)
# =============================================================================
import numpy as np, pandas as pd, semopy
if "load_data" not in globals(): raise SystemExit("Run CELL 0 (setup) first")

# data: December centralized file, read by load_data() (CELL 0)
B_BOOT = 1000

def boot_p(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; B = len(x)
    return min(1.0, 2 * min((np.sum(x <= 0) + 1) / (B + 1), (np.sum(x >= 0) + 1) / (B + 1)))

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(r, 1); return out

def check_variances(m):
    e = m.inspect(); v = e[(e["op"] == "~~") & (e["lval"] == e["rval"])]
    neg = v[v["Estimate"].astype(float) < 0]
    print("variance check:", "OK" if neg.empty else f"NEGATIVE variances -> invalid solution:\n{neg}")

df = load_data()
mat = ["acceso_salud","alimentacion","bienes","dinero","educacion","NSE_subjetivo","trabajo_infancia"]
psy = ["eventos_traumaticos","experiencias_infancia","relaciones"]
sdh = mat + psy
CDR = "cdr_cdrtot"
cov2 = ["female","age"]
pain3 = ["Total_painfull_sites","CP_Frequency","CP_Intensity"]

sin_datos = df[["msoc_ladder_0","msoc_ladder_35","msoc_ladder_rec","msoc_bas","msoc_fin_0"]].isna().all(axis=1)
df.loc[sin_datos, sdh] = np.nan
df = df[df["clinical_diagnosis"].isin(["CN","AD"])].copy()
df["female"] = (df["Sex_1F_2M"] == 1).astype(float).where(df["Sex_1F_2M"].notna())
df["age"] = df["demo_age"]
df["CP_Frequency"] = df["CP_Frequency"].map({2: 1, 3: 2, 4: 3, 1: 4})   # higher = more often; daily = 4
cc = df.dropna(subset=sdh + cov2 + [CDR])
print("complete SDH + covariates + CDR:", len(cc))          # expected 733
zs = lambda s: (s - s.mean()) / s.std()

def model_text(outcomes):
    t  = "MAT =~ " + " + ".join(mat) + "\n"
    t += "PSY =~ " + " + ".join(psy) + "\n"
    t += "MAT ~~ PSY\n"
    t += "MAT ~ female + age\nPSY ~ female + age\n"
    t += f"{CDR} ~ MAT + PSY + female + age\n"              # a paths
    for y in outcomes:
        t += f"{y} ~ MAT + PSY + {CDR} + female + age\n"     # direct and b paths
    for i, a in enumerate(outcomes):
        for b in outcomes[i+1:]:
            t += f"{a} ~~ {b}\n"
    return t

def prep(data, outcomes):
    d = data.dropna(subset=sdh + [CDR] + cov2 + outcomes).copy()
    cols = sdh + [CDR] + outcomes + ["age"]
    d[cols] = d[cols].apply(zs)
    return d

def fit(d, outcomes):
    m = semopy.Model(model_text(outcomes)); m.fit(d); return m

def effects(m, outcomes):
    e = m.inspect(std_est=True); e = e[e["op"] == "~"]
    g = lambda l, r: e[(e["lval"] == l) & (e["rval"] == r)]["Est. Std"].iloc[0]
    out = {f"{f} a (CDR~{f})": g(CDR, f) for f in ["MAT", "PSY"]}    # a paths, once
    for y in outcomes:
        b = g(y, CDR); out[f"{y}: CDR b"] = b
        for f in ["MAT", "PSY"]:
            a, c = g(CDR, f), g(y, f)
            out.update({f"{y}: {f} direct": c, f"{y}: {f} indirect": a*b, f"{y}: {f} total": c + a*b})
    return out

results = []; fits = []
for name, outs, data in [("PART 1", ["CP_1"], cc), ("PART 2", pain3, cc[cc["CP_1"] == 1])]:
    d = prep(data, outs); m = fit(d, outs)
    print(f"\n=== {name} ===  N =", len(d))
    st = semopy.calc_stats(m); print(st[["chi2","DoF","CFI","RMSEA"]].round(3).to_string())
    fits.append({"part": name, "N": len(d), **{k: float(st[k].iloc[0]) for k in ["chi2","DoF","CFI","RMSEA"]}})
    check_variances(m)
    point = effects(m, outs)
    rng = np.random.default_rng(11); rows = []; failed = 0
    for _ in range(B_BOOT):
        try: rows.append(effects(fit(d.iloc[rng.integers(0, len(d), len(d))], outs), outs))
        except Exception: failed += 1
    print(f"bootstrap: {len(rows)} of {B_BOOT} resamples succeeded ({failed} failed)")
    bt = pd.DataFrame(rows)
    for k, v in point.items():
        results.append(dict(part=name, effect=k, estimate=v, ci_low=bt[k].quantile(.025),
                            ci_high=bt[k].quantile(.975), p_boot=boot_p(bt[k])))

res = pd.DataFrame(results); res["p_FDR"] = bh(res["p_boot"])
res["sig_FDR"] = np.where(res["p_FDR"] < .05, "*", "")
print(f"\n=== ALL EFFECTS, BH-FDR across {len(res)} tests ===")
print(res.round(3).to_string(index=False))
save_outputs(res, fits, OUTDIR, "rank6_MAT_PSY_CDRtot", "Rank 6 — Material / psychosocial SDH → CDR total → pain", "")

#%%
# =============================================================================
# S1 - SENSITIVITY: RANK 1 + SITE
# TITLE: Two-part SEM — Rank 1 (CN + AD) adjusted for site [BH-FDR]
# -----------------------------------------------------------------------------
# What it does:
#   Same model as Rank 1, plus site as covariate. Site = ID prefix, which names
#   the site's lead investigator (e.g. AF = Avila, BE = Behrens). Five 0/1
#   dummies (BN, AF, BE, LO, SL) with CU (largest site) as the reference; they
#   adjust SDH, every mediator and every outcome, like sex and age.
#   MA is dropped (1 person in the model sample).
#     Part 1: presence (CP_1), N = 720.  Part 2: with pain, N = 240.
#   NOTE: all 18 SL participants have CP_1 = 1 (check recruitment / coding).
# Key results (Dec 2026, B = 1000, recoded frequency), surviving FDR:
#   Intensity: total 0.21 (p_FDR .038) - robust to site.
#     Indirect via affective 0.038 (p_FDR .17): no longer significant
#     (SDH -> affective falls 0.32 -> 0.20 within sites).
#   Presence: indirect via CDR -0.033 (.022) survives; via NPI 0.032 (.17) does not.
#   Fit: Part 1 CFI = 0.892, RMSEA = 0.069; Part 2 CFI = 0.860, RMSEA = 0.076.
#   Expected chi2: Part 1 = 1169.88, Part 2 = 701.29.
# =============================================================================
import numpy as np, pandas as pd, semopy
if "load_data" not in globals(): raise SystemExit("Run CELL 0 (setup) first")

# data: December centralized file, read by load_data() (CELL 0)
B_BOOT = 1000

def boot_p(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; B = len(x)
    return min(1.0, 2 * min((np.sum(x <= 0) + 1) / (B + 1), (np.sum(x >= 0) + 1) / (B + 1)))

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(r, 1); return out

def check_variances(m):
    e = m.inspect(); v = e[(e["op"] == "~~") & (e["lval"] == e["rval"])]
    neg = v[v["Estimate"].astype(float) < 0]
    print("variance check:", "OK" if neg.empty else f"NEGATIVE variances -> invalid solution:\n{neg}")

df = load_data()
sdh = ["acceso_salud","alimentacion","bienes","dinero","educacion","eventos_traumaticos",
       "experiencias_infancia","NSE_subjetivo","trabajo_infancia","relaciones"]
boxes = ["cdr_memory","cdr_orient","cdr_prblm","cdr_cmnaff","cdr_hobby","cdr_care"]
sym = ["gds_total","gad_total","npi_total"]
pain3 = ["Total_painfull_sites","CP_Frequency","CP_Intensity"]
meds = {"COG": "CDR", "AFF": "affective", "npi_total": "NPI"}

sin_datos = df[["msoc_ladder_0","msoc_ladder_35","msoc_ladder_rec","msoc_bas","msoc_fin_0"]].isna().all(axis=1)
df.loc[sin_datos, sdh] = np.nan
df = df[df["clinical_diagnosis"].isin(["CN","AD"])].copy()
df["site"] = df["ID"].astype(str).str.extract(r"^([A-Za-z]+)")[0]
n_site = df["site"].value_counts()
df = df[df["site"].isin(n_site.index[n_site >= 10])].copy()       # sites with < 10 people dropped
sites = ["site_" + s_ for s_ in sorted(df["site"].unique()) if s_ != "CU"]   # reference: CU
for s_ in sites:
    df[s_] = (df["site"] == s_[5:]).astype(float)
cov2 = ["female","age"] + sites
print("site dummies (ref. CU):", sites)
print("site counts:", df["site"].value_counts().to_dict())
df["female"] = (df["Sex_1F_2M"] == 1).astype(float).where(df["Sex_1F_2M"].notna())
df["age"] = df["demo_age"]
df["CP_Frequency"] = df["CP_Frequency"].map({2: 1, 3: 2, 4: 3, 1: 4})   # higher = more often; daily = 4
cc = df.dropna(subset=sdh + cov2 + boxes + sym)
print("complete SDH + covariates + CDR + symptoms:", len(cc))
zs = lambda s: (s - s.mean()) / s.std()

def model_text(outcomes):
    t  = "SDH =~ " + " + ".join(sdh) + "\n"
    t += "COG =~ " + " + ".join(boxes) + "\n"
    t += "AFF =~ gds_total + gad_total\n"
    t += "eventos_traumaticos ~~ experiencias_infancia\n"
    t += "SDH ~ " + " + ".join(cov2) + "\n"
    for mm in meds:                                              # a paths
        t += f"{mm} ~ SDH + " + " + ".join(cov2) + "\n"
    t += "COG ~~ AFF\nCOG ~~ npi_total\nAFF ~~ npi_total\n"     # mediator residuals
    for y in outcomes:                                           # direct and b paths
        t += f"{y} ~ SDH + COG + AFF + npi_total + " + " + ".join(cov2) + "\n"
    for i, a in enumerate(outcomes):
        for b in outcomes[i+1:]:
            t += f"{a} ~~ {b}\n"
    return t

def prep(data, outcomes):
    d = data.dropna(subset=sdh + boxes + sym + cov2 + outcomes).copy()
    cols = sdh + boxes + sym + outcomes + ["age"]       # site dummies and female stay 0/1
    d[cols] = d[cols].apply(zs)
    return d

def fit(d, outcomes):
    m = semopy.Model(model_text(outcomes)); m.fit(d); return m

def effects(m, outcomes):
    e = m.inspect(std_est=True); e = e[e["op"] == "~"]
    g = lambda l, r: e[(e["lval"] == l) & (e["rval"] == r)]["Est. Std"].iloc[0]
    a = {mm: g(mm, "SDH") for mm in meds}
    out = {f"a: {lab} ~ SDH": a[mm] for mm, lab in meds.items()}
    for y in outcomes:
        c = g(y, "SDH"); out[f"{y}: direct"] = c; tot = c
        for mm, lab in meds.items():
            b = g(y, mm); out[f"{y}: b {lab}"] = b
            out[f"{y}: indirect via {lab}"] = a[mm] * b; tot += a[mm] * b
        out[f"{y}: total"] = tot
    return out

results = []; fits = []
for name, outs, data in [("PART 1", ["CP_1"], cc), ("PART 2", pain3, cc[cc["CP_1"] == 1])]:
    d = prep(data, outs); m = fit(d, outs)
    print(f"\n=== {name} ===  N =", len(d))
    st = semopy.calc_stats(m); print(st[["chi2","DoF","CFI","RMSEA"]].round(3).to_string())
    fits.append({"part": name, "N": len(d), **{k: float(st[k].iloc[0]) for k in ["chi2","DoF","CFI","RMSEA"]}})
    check_variances(m)
    point = effects(m, outs)
    rng = np.random.default_rng(11); rows = []; failed = 0
    for _ in range(B_BOOT):
        try: rows.append(effects(fit(d.iloc[rng.integers(0, len(d), len(d))], outs), outs))
        except Exception: failed += 1
    print(f"bootstrap: {len(rows)} of {B_BOOT} resamples succeeded ({failed} failed)")
    bt = pd.DataFrame(rows)
    for k, v in point.items():
        results.append(dict(part=name, effect=k, estimate=v, ci_low=bt[k].quantile(.025),
                            ci_high=bt[k].quantile(.975), p_boot=boot_p(bt[k])))

res = pd.DataFrame(results); res["p_FDR"] = bh(res["p_boot"])
res["sig_FDR"] = np.where(res["p_FDR"] < .05, "*", "")
print(f"\n=== ALL EFFECTS, BH-FDR across {len(res)} tests ===")
print(res.round(3).to_string(index=False))
save_outputs(res, fits, OUTDIR, "S1_rank1_plus_site", "Sensitivity — Rank 1 adjusted for site (CN + AD)", "Site dummies (ref. CU) adjust every path.")

#%%
# =============================================================================
# F1 - FIGURE: PATH DIAGRAM OF THE MAIN MODEL (RANK 1)
# -----------------------------------------------------------------------------
# Draws SDH -> (CDR, depression + anxiety, NPI) -> pain from the Rank 1 CSV
# (run the Rank 1 cell first). Panel a: presence (Part 1); panel b: intensity
# (Part 2). Solid black arrows and * = survive BH-FDR; dashed grey = do not.
# Sites and frequency are not drawn (no effects survive). Saves
# rank1_path_diagram.png in OUTDIR.
# =============================================================================
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, FancyArrowPatch
if "OUTDIR" not in globals(): raise SystemExit("Run CELL 0 (setup) first")
R1DIR = os.path.join(OUTDIR, "rank1_parallel_CN_AD")
res = pd.read_csv(os.path.join(R1DIR, "rank1_parallel_CN_AD_effects_FDR.csv"))
fits = pd.read_csv(os.path.join(R1DIR, "rank1_parallel_CN_AD_fit.csv"))
N = dict(zip(fits["part"], fits["N"]))

def E(part, eff):
    r = res[(res["part"] == part) & (res["effect"] == eff)].iloc[0]
    return r["estimate"], r["p_FDR"] < .05
fmt = lambda v: f"{v:.2f}".replace("-", "−")
COL = {"SDH": "#1f5fa8", "COG": "#6a6a6a", "affective": "#7b4fa0", "NPI": "#2e8b57"}; NS = "#b8b8b8"

def ell(ax, xy, txt, c, w, h):
    ax.add_patch(Ellipse(xy, w, h, fc=c, ec="none", alpha=0.16))
    ax.add_patch(Ellipse(xy, w, h, fc="none", ec=c, lw=1.2))
    ax.text(*xy, txt, ha="center", va="center", fontsize=8)
def box(ax, xy, txt):
    ax.add_patch(FancyBboxPatch((xy[0]-1.0, xy[1]-0.42), 2.0, 0.84, boxstyle="round,pad=0.02",
                                fc="#f2f2f2", ec="0.35", lw=1.0))
    ax.text(*xy, txt, ha="center", va="center", fontsize=8)
def sty(sig): return dict(color="black" if sig else NS, lw=1.4 if sig else 0.9, ls="-" if sig else (0, (3, 2)))
def arr(ax, p0, p1, v, sig, lab):
    s_ = sty(sig)
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, lw=s_["lw"], color=s_["color"],
                                 linestyle=s_["ls"], shrinkA=0, shrinkB=0))
    ax.text(*lab, fmt(v) + ("*" if sig else ""), ha="center", va="center", fontsize=7,
            color="black" if sig else "0.45", bbox=dict(fc="white", ec="none", pad=0.4))

S, C, A, Nn, O = (1.3, 3.0), (5.0, 4.7), (5.0, 3.0), (5.0, 1.3), (8.8, 3.0)
med = [("CDR", "Cognitive decline\n(CDR)", C, "COG"), ("affective", "Depression +\nanxiety", A, "affective"),
       ("NPI", "Neuropsychiatric\nsymptoms (NPI)", Nn, "NPI")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
for ax, (part, y, ylab, title) in zip(axes, [
        ("PART 1", "CP_1", "Chronic pain\npresence", f"a   Part 1: everyone (n = {N['PART 1']})"),
        ("PART 2", "CP_Intensity", "Pain\nintensity", f"b   Part 2: people with pain (n = {N['PART 2']})")]):
    ax.set_xlim(-0.1, 10.1); ax.set_ylim(0.45, 6.35); ax.axis("off"); ax.set_title(title, loc="left", fontsize=9)
    ell(ax, S, "Social\ndeterminants\n(SDH)", COL["SDH"], 2.4, 1.6)
    for k, t, xy, ck in med: ell(ax, xy, t, COL[ck], 2.6, 1.1)
    box(ax, O, ylab)
    for k, t, xy, ck in med:
        av, asg = E(part, f"a: {k} ~ SDH"); bv, bsg = E(part, f"{y}: b {k}")
        dy = 0.45 if xy[1] > 3 else (-0.45 if xy[1] < 3 else 0)
        arr(ax, (S[0]+1.15, S[1]+dy), (xy[0]-1.3, xy[1]), av, asg,
            ((S[0]+xy[0])/2-0.1, (S[1]+xy[1])/2 + (0.3 if xy[1] >= 3 else -0.3)))
        arr(ax, (xy[0]+1.3, xy[1]), (O[0]-1.0, O[1] + (0.3 if xy[1] > 3 else (-0.3 if xy[1] < 3 else 0))), bv, bsg,
            ((xy[0]+O[0])/2+0.25, (xy[1]+O[1])/2 + (0.3 if xy[1] >= 3 else -0.3)))
    dv, dsg = E(part, f"{y}: direct"); s_ = sty(dsg); top = 5.85
    ax.plot([S[0], S[0], O[0]], [S[1]+0.8, top, top], color=s_["color"], lw=s_["lw"], ls=s_["ls"])
    ax.add_patch(FancyArrowPatch((O[0], top), (O[0], O[1]+0.42), arrowstyle="-|>", mutation_scale=9,
                                 lw=s_["lw"], color=s_["color"], linestyle=s_["ls"], shrinkA=0, shrinkB=0))
    ax.text(5.0, top, f"direct {fmt(dv)}{'*' if dsg else ''}", ha="center", va="center", fontsize=7,
            color="black" if dsg else "0.45", bbox=dict(fc="white", ec="none", pad=0.6))
    tv, tsg = E(part, f"{y}: total")
    ax.text(O[0], O[1]-0.6, f"total {fmt(tv)}{'*' if tsg else ''}", ha="center", va="top", fontsize=7,
            color="black" if tsg else "0.45")
fig.text(0.01, 0.01, "Standardized estimates. Solid arrows and * = survive FDR correction; dashed = do not. "
         "Sex and age adjust all paths (not drawn).", fontsize=7, color="0.35", ha="left", va="bottom")
fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.07, wspace=0.04)
out = os.path.join(R1DIR, "rank1_path_diagram.png"); fig.savefig(out, dpi=400, bbox_inches="tight"); plt.close(fig)
print("saved:", out)

