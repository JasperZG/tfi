"""
Nested forward model of redox cycling at a STATIONARY delta-plain column,
Cherokee Group (Desmoinesian, Middle Pennsylvanian), Osage County, Oklahoma.

This extends the minimal Monte Carlo (model.py) with the three things that make
the result realistic for the mid-continent cyclothems:

  (a) CALIBRATION to the Bartlesville-Skinner deltaic system of the Cherokee
      Group (literature-informed channel depths, aggradation, cyclothem scale).
  (b) DIFFERENTIAL COMPACTION - peat -> coal compacts ~8x, mud ~2.5x, sand ~1.3x,
      so the PRESERVED column looks nothing like the deposited thicknesses.
  (c) GLACIOEUSTATIC SEA LEVEL - a ~100 kyr (+ 400 kyr) Gondwanan-ice signal
      drives transgressive/regressive cyclothems. The fast avulsion redox
      flicker (~10^3-10^4 yr) is then NESTED inside the slow eustatic envelope
      (~10^5 yr), reproducing the two-timescale structure of the real strata.

Regime at the fixed column is set by relative water depth  w = RSL(t) - z(t):

    w < 0            subaerial exposure   -> paleosol (OXIC, hiatus)
    0 <= w < wDelta  delta plain          -> avulsion process:
                                              captured channel -> sand  (OXIC)
                                              swamp between     -> peat  (ANOXIC)
    wDelta <= w < wF  prodelta            -> gray marine mud   (OXIC/dysoxic)
    w >= wF          max flooding         -> black shale       (ANOXIC)

The "oxic/anoxic switch" you asked about is the OXIC<->ANOXIC transition of this
facies/redox state through time.

Run:  python model_v2.py
"""

from dataclasses import dataclass
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# --------------------------------------------------------------------------- #
# Facies definitions
#   redox:   +1 oxic, -1 anoxic
#   rate:    ORIGINAL (uncompacted) deposition rate, mm/yr
#   compact: original thickness / preserved thickness
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Facies:
    name: str
    redox: int
    rate_mm_yr: float
    compaction: float
    color: str


CHANNEL_SAND = Facies("channel sand", +1, 6.0, 1.3, "#d4a017")
SWAMP_COAL = Facies("swamp peat/coal", -1, 2.0, 8.0, "#111111")
PRODELTA_MUD = Facies("prodelta mud", +1, 1.2, 2.5, "#7d8471")
BLACK_SHALE = Facies("marine black shale", -1, 0.18, 3.0, "#2b1b3d")
PALEOSOL = Facies("paleosol (exposure)", +1, 0.0, 1.0, "#9c5b2e")

FACIES_LIST = [CHANNEL_SAND, SWAMP_COAL, PRODELTA_MUD, BLACK_SHALE, PALEOSOL]


# --------------------------------------------------------------------------- #
# Parameters  (Cherokee Group / Bartlesville-Skinner deltaic system)
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    # --- delta-plain avulsion process ---------------------------------------
    channel_depth_m: float = 10.0     # Bartlesville-type distributary channel
    aggradation_mm_yr: float = 5.0    # active-lobe aggradation -> T_av ~ 2 kyr
    capture_prob: float = 0.15        # belt width / delta-plain width

    # --- depth thresholds for the regime ladder (m) -------------------------
    w_delta: float = 12.0             # delta plain -> prodelta
    w_flood: float = 28.0             # prodelta -> restricted black shale

    # --- glacioeustasy ------------------------------------------------------
    # The delta aggrades in pace with subsidence, so the column's net water
    # depth is the EUSTATIC envelope oscillating about a mean depth rsl0.
    eustatic_amp_100: float = 28.0    # m, 100 kyr eccentricity term
    eustatic_amp_400: float = 14.0    # m, 400 kyr term
    period_100: float = 100e3
    period_400: float = 400e3
    rsl0_m: float = 10.0              # mean water depth at the column (m)

    # --- run controls -------------------------------------------------------
    dt_yr: float = 250.0              # time step (fine vs both signals)
    total_time_yr: float = 1.2e6      # ~ several cyclothems
    seed: int = 7


# --------------------------------------------------------------------------- #
# Sea level
# --------------------------------------------------------------------------- #
def water_depth(t, p: Params):
    """Relative water depth at the column = mean depth + glacioeustatic signal.
    (The delta aggrades in pace with subsidence, so only eustasy modulates w.)"""
    eust = (p.eustatic_amp_100 * np.sin(2 * np.pi * t / p.period_100)
            + p.eustatic_amp_400 * np.sin(2 * np.pi * t / p.period_400 + 0.7))
    return p.rsl0_m + eust


def choose_facies(w, p: Params, captured):
    """Map water depth (and delta-plain capture state) to a facies."""
    if w < 0.0:
        return PALEOSOL
    if w < p.w_delta:
        return CHANNEL_SAND if captured else SWAMP_COAL
    if w < p.w_flood:
        return PRODELTA_MUD
    return BLACK_SHALE


# --------------------------------------------------------------------------- #
# Forward model
# --------------------------------------------------------------------------- #
def run_forward(p: Params):
    rng = np.random.default_rng(p.seed)
    n = int(p.total_time_yr / p.dt_yr)

    t = np.arange(n) * p.dt_yr
    T_av = p.channel_depth_m / (p.aggradation_mm_yr / 1000.0)   # mean interval
    p_avulse = 1.0 - np.exp(-p.dt_yr / T_av)                    # per-step prob

    captured = rng.random() < p.capture_prob

    water = water_depth(t, p)        # vectorized eustatic envelope
    facies_idx = np.empty(n, dtype=int)
    dep_thick = np.empty(n)          # ORIGINAL thickness this step (m)

    fac_index = {f: i for i, f in enumerate(FACIES_LIST)}

    for i in range(n):
        # avulsion is a Poisson process; re-rolls capture (matters on the plain)
        if rng.random() < p_avulse:
            captured = rng.random() < p.capture_prob

        f = choose_facies(water[i], p, captured)
        facies_idx[i] = fac_index[f]
        dep_thick[i] = f.rate_mm_yr / 1000.0 * p.dt_yr   # 0 for paleosol

    return {
        "t": t, "water": water,
        "facies_idx": facies_idx, "dep_thick": dep_thick,
        "redox": np.array([FACIES_LIST[i].redox for i in facies_idx]),
        "T_av": T_av,
    }


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def yr(x):
    if x >= 1e6:
        return f"{x/1e6:.2f} Myr"
    if x >= 1e3:
        return f"{x/1e3:.1f} kyr"
    return f"{x:.0f} yr"


def redox_switch_period(res, p):
    """Mean time between OXIC<->ANOXIC transitions over the whole history."""
    flips = np.sum(res["redox"][1:] != res["redox"][:-1])
    return p.total_time_yr / flips if flips else np.inf


def deltaplain_switch_period(res, p):
    """Switch period restricted to the delta-plain phases (channel vs swamp),
    i.e. the fast autogenic avulsion flicker only."""
    fi = res["facies_idx"]
    on_plain = (fi == 0) | (fi == 1)            # channel sand or swamp
    time_on_plain = on_plain.sum() * p.dt_yr
    # count flips between consecutive delta-plain steps
    seq = res["redox"][on_plain]
    flips = np.sum(seq[1:] != seq[:-1]) if seq.size > 1 else 0
    return (time_on_plain / flips) if flips else np.inf, time_on_plain


def cyclothem_period(res, p):
    """Estimate dominant cyclothem period from the black-shale (max-flooding)
    recurrence - the classic cyclothem marker bed."""
    is_bs = res["facies_idx"] == 3
    # find starts of black-shale intervals
    starts = np.where((is_bs[1:]) & (~is_bs[:-1]))[0]
    if len(starts) < 2:
        return np.nan
    return np.mean(np.diff(starts)) * p.dt_yr


def facies_time_fractions(res, p):
    frac = {}
    for i, f in enumerate(FACIES_LIST):
        frac[f.name] = np.mean(res["facies_idx"] == i)
    return frac


def print_summary(p, res):
    line = "-" * 68
    print(line)
    print("NESTED FORWARD MODEL - Cherokee Group deltaic redox cycling")
    print("Osage County, Oklahoma  (Desmoinesian, Bartlesville-Skinner system)")
    print(line)
    print(f"channel depth {p.channel_depth_m:.0f} m | aggradation "
          f"{p.aggradation_mm_yr:.0f} mm/yr | capture p {p.capture_prob:.2f}")
    print(f"eustasy +-{p.eustatic_amp_100:.0f} m @100 kyr, "
          f"+-{p.eustatic_amp_400:.0f} m @400 kyr | mean depth "
          f"{p.rsl0_m:.0f} m")
    print(f"history {yr(p.total_time_yr)} at dt = {p.dt_yr:.0f} yr")
    print(line)

    sw_all = redox_switch_period(res, p)
    sw_plain, t_plain = deltaplain_switch_period(res, p)
    cyc = cyclothem_period(res, p)

    print("TWO NESTED TIMESCALES")
    print(f"  fast  - avulsion redox flicker (delta-plain only): {yr(sw_plain)}")
    print(f"  slow  - cyclothem (black-shale recurrence)       : {yr(cyc)}")
    print(f"  whole-record mean oxic<->anoxic switch period     : {yr(sw_all)}")
    print(line)
    print("TIME SPENT IN EACH FACIES")
    for name, fr in facies_time_fractions(res, p).items():
        bar = "#" * int(round(fr * 40))
        print(f"  {name:<22}{fr*100:5.1f} %  {bar}")
    print(line)

    # preserved thicknesses (compaction-corrected)
    pres = res["dep_thick"] / np.array(
        [FACIES_LIST[i].compaction for i in res["facies_idx"]])
    tot_dep = res["dep_thick"].sum()
    tot_pres = pres.sum()
    coal = pres[res["facies_idx"] == 1].sum()
    print(f"total deposited (decompacted): {tot_dep:5.1f} m")
    print(f"total preserved (compacted)  : {tot_pres:5.1f} m  "
          f"(compaction removed {100*(1-tot_pres/tot_dep):.0f}%)")
    print(f"preserved COAL thickness     : {coal:5.2f} m  "
          f"(from {res['dep_thick'][res['facies_idx']==1].sum():.1f} m peat)")
    print(line)
    print("HEADLINE")
    print(f"  A fixed Cherokee delta-plain column flips oxic<->anoxic every")
    print(f"  ~{yr(sw_plain)} from avulsion, all nested inside ~{yr(cyc)}")
    print(f"  glacioeustatic cyclothems.")
    print(line)
    return pres


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def make_plots(p, res, pres, outdir="figures"):
    os.makedirs(outdir, exist_ok=True)
    t_kyr = res["t"] / 1e3

    # ---- Fig 1: time series, nested signals ---------------------------------
    win = (t_kyr >= 0) & (t_kyr <= 500)        # first 500 kyr window
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True,
                           height_ratios=[2, 1, 1])

    ax[0].plot(t_kyr[win], res["water"][win], color="#1f6feb", lw=1.4,
               label="relative water depth")
    ax[0].axhline(0, color="#9c5b2e", lw=0.8, ls="--")
    ax[0].axhline(p.w_delta, color="#7d8471", lw=0.8, ls="--")
    ax[0].axhline(p.w_flood, color="#2b1b3d", lw=0.8, ls="--")
    ax[0].axhspan(-50, 0, color="#9c5b2e", alpha=0.10)
    ax[0].axhspan(0, p.w_delta, color="#d4a017", alpha=0.10)
    ax[0].axhspan(p.w_delta, p.w_flood, color="#7d8471", alpha=0.12)
    ax[0].axhspan(p.w_flood, 60, color="#2b1b3d", alpha=0.12)
    ax[0].set_ylim(res["water"].min() - 3, res["water"].max() + 3)
    ax[0].set_ylabel("water depth (m)")
    ax[0].invert_yaxis()                       # deeper = down
    ax[0].legend(loc="upper right", fontsize=8)
    ax[0].set_title("Nested forward model — eustasy drives cyclothems; "
                    "avulsion drives the fast redox flicker")

    # facies strip
    for i, f in enumerate(FACIES_LIST):
        m = win & (res["facies_idx"] == i)
        ax[1].fill_between(t_kyr, 0, 1, where=(res["facies_idx"] == i) & win,
                           color=f.color, step="mid")
    ax[1].set_yticks([]); ax[1].set_ylabel("facies")
    ax[1].set_xlim(0, 500)

    # redox strip
    ax[2].fill_between(t_kyr, 0, 1, where=(res["redox"] == 1) & win,
                       color="#d4a017", step="mid")
    ax[2].fill_between(t_kyr, 0, 1, where=(res["redox"] == -1) & win,
                       color="#222222", step="mid")
    ax[2].set_yticks([]); ax[2].set_ylabel("redox")
    ax[2].set_xlabel("time (kyr)")

    handles = [Patch(color=f.color, label=f.name) for f in FACIES_LIST]
    handles += [Patch(color="#d4a017", label="OXIC"),
                Patch(color="#222222", label="ANOXIC")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    fig.savefig(f"{outdir}/v2_timeseries.png", dpi=130, bbox_inches="tight")

    # ---- Fig 2: preserved stratigraphic column (compacted) ------------------
    top = np.cumsum(pres)
    base = top - pres
    fig2, axc = plt.subplots(figsize=(3.4, 10))
    for b, t_, i in zip(base, top, res["facies_idx"]):
        if t_ - b <= 0:
            continue
        axc.fill_betweenx([b, t_], 0, 1, color=FACIES_LIST[i].color)
    axc.set_ylim(top.max(), 0)
    axc.set_xlim(0, 1); axc.set_xticks([])
    axc.set_ylabel("preserved thickness (m)")
    axc.set_title("Synthetic Cherokee column\n(compaction-corrected)",
                  fontsize=10)
    handles = [Patch(color=f.color, label=f.name) for f in FACIES_LIST]
    axc.legend(handles=handles, loc="lower right", fontsize=7)
    fig2.tight_layout()
    fig2.savefig(f"{outdir}/v2_column.png", dpi=130)

    # ---- Fig 3: compaction effect ------------------------------------------
    fig3, ax3 = plt.subplots(figsize=(7, 5))
    names = [f.name for f in FACIES_LIST]
    dep = [res["dep_thick"][res["facies_idx"] == i].sum()
           for i in range(len(FACIES_LIST))]
    prs = [pres[res["facies_idx"] == i].sum() for i in range(len(FACIES_LIST))]
    x = np.arange(len(names))
    ax3.bar(x - 0.2, dep, 0.4, label="deposited (decompacted)", color="#9ecae1")
    ax3.bar(x + 0.2, prs, 0.4, label="preserved (compacted)", color="#3182bd")
    ax3.set_xticks(x); ax3.set_xticklabels(names, rotation=25, ha="right",
                                           fontsize=8)
    ax3.set_ylabel("cumulative thickness (m)")
    ax3.set_title("Differential compaction by facies")
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig(f"{outdir}/v2_compaction.png", dpi=130)

    print(f"\nFigures -> ./{outdir}/  "
          "(v2_timeseries.png, v2_column.png, v2_compaction.png)")


# --------------------------------------------------------------------------- #
def main():
    p = Params()
    res = run_forward(p)
    pres = print_summary(p, res)
    make_plots(p, res, pres)


if __name__ == "__main__":
    main()
