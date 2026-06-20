"""
Stochastic avulsion model of oxic <-> anoxic switching for a STATIONARY column
of land on a delta plain.

Context
-------
A fixed point on a delta plain alternates between two redox states:

    OXIC   - the active distributary channel belt occupies this location.
             Flowing, aerated water; coarse permeable sand; frequent flushing.
    ANOXIC - the channel has avulsed away; the point sits in an
             interdistributary bay/swamp. Stagnant, restricted water; peat /
             organic-rich mud accumulates; reducing conditions.

The switch is driven by AVULSION. We model avulsion as a stochastic point
process. The recurrence interval follows the super-elevation setup criterion

        T_avulsion ~ channel_depth / aggradation_rate

(a channel avulses once it has aggraded ~one channel-depth above the
surrounding floodplain). At each avulsion the channel relocates somewhere on
the delta plain; it lands on our fixed column with capture probability

        p ~ channel_belt_width / delta_plain_width

This reproduces the natural asymmetry seen in Pennsylvanian deltaic cyclothems
of Osage County, Oklahoma: thin, infrequent channel-sand (oxic) intervals
separated by thick, long-lived swamp/shale/coal (anoxic) intervals.

Run:
    python model.py
Outputs summary statistics to stdout and figures to ./figures/.
"""

from dataclasses import dataclass, field
import os
import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    # --- avulsion timing (super-elevation setup: T = depth / aggradation) ---
    channel_depth_m: float = 8.0       # mean bankfull channel depth
    channel_depth_cv: float = 0.30     # coeff. of variation (lognormal)
    aggradation_mm_yr: float = 5.0     # active-lobe aggradation rate
    aggradation_cv: float = 0.30

    # --- spatial capture: prob. an avulsion lands the belt on our column ----
    capture_prob: float = 0.15         # ~ belt width / delta-plain width

    # --- accumulation rates building the PRESERVED column (decompacted) -----
    oxic_accum_mm_yr: float = 6.0      # channel + levee sand
    anoxic_accum_mm_yr: float = 1.5    # interdistributary mud + peat

    # --- simulation controls ------------------------------------------------
    total_time_yr: float = 2.0e6       # length of each simulated history
    n_trials: int = 3000
    seed: int = 42


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def lognormal_params(mean, cv):
    """Return (mu, sigma) of an underlying normal so that the lognormal has the
    requested arithmetic mean and coefficient of variation."""
    sigma = np.sqrt(np.log(1.0 + cv ** 2))
    mu = np.log(mean) - 0.5 * sigma ** 2
    return mu, sigma


def draw_lognormal(rng, mean, cv, size):
    mu, sigma = lognormal_params(mean, cv)
    return rng.lognormal(mu, sigma, size)


def run_lengths(states):
    """Yield (state, run_length) for maximal runs of equal values."""
    if len(states) == 0:
        return
    start = 0
    for i in range(1, len(states)):
        if states[i] != states[i - 1]:
            yield states[start], i - start
            start = i
    yield states[start], len(states) - start


# --------------------------------------------------------------------------- #
# Core simulation
# --------------------------------------------------------------------------- #
def simulate_trial(p: Params, rng):
    """Simulate one fixed column. Returns dict of per-avulsion-cycle arrays."""
    # Pre-draw a generous batch of cycles, then truncate at total_time.
    mean_T = p.channel_depth_m / (p.aggradation_mm_yr / 1000.0)
    n_guess = int(2.5 * p.total_time_yr / mean_T) + 50

    depth = draw_lognormal(rng, p.channel_depth_m, p.channel_depth_cv, n_guess)
    agg = draw_lognormal(rng, p.aggradation_mm_yr, p.aggradation_cv, n_guess)
    dt = depth / (agg / 1000.0)                      # yr  (m / (m/yr))

    cum = np.cumsum(dt)
    keep = np.searchsorted(cum, p.total_time_yr) + 1
    dt = dt[:keep]

    oxic = rng.random(keep) < p.capture_prob         # True = oxic (channel)
    accum = np.where(oxic, p.oxic_accum_mm_yr, p.anoxic_accum_mm_yr)  # mm/yr
    thickness = accum / 1000.0 * dt                  # m deposited this cycle

    return {"dt": dt, "oxic": oxic, "thickness": thickness}


def simulate_ensemble(p: Params):
    rng = np.random.default_rng(p.seed)

    avulsion_intervals = []
    oxic_spell_yr, anoxic_spell_yr = [], []
    oxic_thick, anoxic_thick = [], []
    full_cycle_yr = []
    switch_periods = []          # mean time between ANY state change, per trial
    representative = None

    for k in range(p.n_trials):
        tr = simulate_trial(p, rng)
        avulsion_intervals.append(tr["dt"])

        # spells = maximal runs of identical redox state
        idx = 0
        spell_durations = []
        for state, rl in run_lengths(tr["oxic"]):
            dur = tr["dt"][idx:idx + rl].sum()
            thk = tr["thickness"][idx:idx + rl].sum()
            if state:
                oxic_spell_yr.append(dur); oxic_thick.append(thk)
            else:
                anoxic_spell_yr.append(dur); anoxic_thick.append(thk)
            spell_durations.append(dur)
            idx += rl

        # full oxic->anoxic->oxic cycles: sum adjacent (anoxic, oxic) pairs
        for a, o in zip(anoxic_spell_yr[-1:], oxic_spell_yr[-1:]):
            pass  # (handled below at ensemble level)

        # switch period for this trial
        n_switches = int(np.sum(tr["oxic"][1:] != tr["oxic"][:-1]))
        if n_switches > 0:
            switch_periods.append(tr["dt"].sum() / n_switches)

        if k == 0:
            representative = tr

    avulsion_intervals = np.concatenate(avulsion_intervals)
    oxic_spell_yr = np.array(oxic_spell_yr)
    anoxic_spell_yr = np.array(anoxic_spell_yr)

    # Analytic full-cycle period (oxic spell + anoxic spell), reported from means
    full_cycle_yr = oxic_spell_yr.mean() + anoxic_spell_yr.mean()

    return {
        "avulsion_intervals": avulsion_intervals,
        "oxic_spell_yr": oxic_spell_yr,
        "anoxic_spell_yr": anoxic_spell_yr,
        "oxic_thick": np.array(oxic_thick),
        "anoxic_thick": np.array(anoxic_thick),
        "switch_periods": np.array(switch_periods),
        "full_cycle_yr": full_cycle_yr,
        "representative": representative,
    }


# --------------------------------------------------------------------------- #
# Analytic cross-check (closed form)
# --------------------------------------------------------------------------- #
def analytic_summary(p: Params):
    """Closed-form expectations for sanity-checking the Monte Carlo."""
    mean_T = p.channel_depth_m / (p.aggradation_mm_yr / 1000.0)
    pc = p.capture_prob
    mean_oxic = mean_T / (1.0 - pc)        # run of consecutive captures
    mean_anoxic = mean_T / pc              # run of consecutive non-captures
    full_cycle = mean_T / (pc * (1.0 - pc))
    switch_period = mean_T / (2.0 * pc * (1.0 - pc))
    return {
        "mean_avulsion_T": mean_T,
        "mean_oxic_spell": mean_oxic,
        "mean_anoxic_spell": mean_anoxic,
        "full_cycle": full_cycle,
        "switch_period": switch_period,
    }


# --------------------------------------------------------------------------- #
# Reporting + plots
# --------------------------------------------------------------------------- #
def yr(x):
    if x >= 1e6:
        return f"{x/1e6:.2f} Myr"
    if x >= 1e3:
        return f"{x/1e3:.2f} kyr"
    return f"{x:.0f} yr"


def print_summary(p, res, ana):
    line = "-" * 64
    print(line)
    print("STOCHASTIC AVULSION MODEL  -  oxic/anoxic switching at a fixed column")
    print(line)
    print(f"channel depth      : {p.channel_depth_m:.1f} m  (CV {p.channel_depth_cv})")
    print(f"aggradation rate   : {p.aggradation_mm_yr:.1f} mm/yr  (CV {p.aggradation_cv})")
    print(f"capture prob (p)   : {p.capture_prob:.2f}")
    print(f"trials             : {p.n_trials}   history each: {yr(p.total_time_yr)}")
    print(line)
    print(f"{'quantity':<22}{'Monte Carlo (median | mean)':<30}{'analytic':<12}")
    print(line)

    def row(name, mc_arr, ana_val):
        print(f"{name:<22}{yr(np.median(mc_arr)):<10} | {yr(np.mean(mc_arr)):<14}"
              f"{yr(ana_val):<12}")

    row("avulsion interval", res["avulsion_intervals"], ana["mean_avulsion_T"])
    row("oxic spell", res["oxic_spell_yr"], ana["mean_oxic_spell"])
    row("anoxic spell", res["anoxic_spell_yr"], ana["mean_anoxic_spell"])
    row("switch period", res["switch_periods"], ana["switch_period"])
    print(line)
    print(f"full oxic->anoxic->oxic cycle (mean): {yr(res['full_cycle_yr'])}"
          f"   [analytic {yr(ana['full_cycle'])}]")
    print(f"mean oxic-layer thickness : {res['oxic_thick'].mean():.2f} m")
    print(f"mean anoxic-layer thickness: {res['anoxic_thick'].mean():.2f} m")
    frac_oxic = res["oxic_spell_yr"].sum() / (
        res["oxic_spell_yr"].sum() + res["anoxic_spell_yr"].sum())
    print(f"fraction of time OXIC      : {frac_oxic*100:.1f} %")
    print(line)
    print("HEADLINE: a stationary column flips oxic<->anoxic roughly every")
    print(f"          {yr(np.median(res['switch_periods']))} (median switch period);")
    print(f"          full redox cycle ~ {yr(res['full_cycle_yr'])}.")
    print(line)


def make_plots(p, res, outdir="figures"):
    os.makedirs(outdir, exist_ok=True)

    # ---- Fig 1: distributions ------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    ax[0, 0].hist(res["avulsion_intervals"] / 1e3, bins=60, color="#4c72b0")
    ax[0, 0].set_title("Avulsion recurrence interval")
    ax[0, 0].set_xlabel("kyr"); ax[0, 0].set_ylabel("count")
    ax[0, 0].axvline(np.median(res["avulsion_intervals"]) / 1e3,
                     color="k", ls="--", lw=1)

    bins = np.logspace(np.log10(0.1), np.log10(200), 50)
    ax[0, 1].hist(res["anoxic_spell_yr"] / 1e3, bins=bins, alpha=0.7,
                  color="#55a868", label="anoxic (swamp)")
    ax[0, 1].hist(res["oxic_spell_yr"] / 1e3, bins=bins, alpha=0.7,
                  color="#c44e52", label="oxic (channel)")
    ax[0, 1].set_xscale("log")
    ax[0, 1].set_title("Redox spell durations")
    ax[0, 1].set_xlabel("kyr (log)"); ax[0, 1].set_ylabel("count")
    ax[0, 1].legend()

    ax[1, 0].hist(res["switch_periods"] / 1e3, bins=50, color="#8172b3")
    ax[1, 0].set_title("Per-history mean switch period")
    ax[1, 0].set_xlabel("kyr"); ax[1, 0].set_ylabel("count")
    ax[1, 0].axvline(np.median(res["switch_periods"]) / 1e3,
                     color="k", ls="--", lw=1)

    ax[1, 1].hist(res["anoxic_thick"], bins=40, alpha=0.7,
                  color="#55a868", label="anoxic")
    ax[1, 1].hist(res["oxic_thick"], bins=40, alpha=0.7,
                  color="#c44e52", label="oxic")
    ax[1, 1].set_title("Preserved layer thickness")
    ax[1, 1].set_xlabel("m"); ax[1, 1].set_ylabel("count")
    ax[1, 1].legend()

    fig.suptitle("Stochastic avulsion model — Osage County deltaic redox cycling",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(f"{outdir}/distributions.png", dpi=130)

    # ---- Fig 2: synthetic stratigraphic column ------------------------------
    tr = res["representative"]
    thick = tr["thickness"]
    oxic = tr["oxic"]
    top = np.cumsum(thick)
    base = top - thick

    window_m = 60.0
    mask = base < window_m

    fig2, axc = plt.subplots(figsize=(3.2, 9))
    for b, t, ox in zip(base[mask], top[mask], oxic[mask]):
        axc.fill_betweenx([b, min(t, window_m)], 0, 1,
                          color="#c9a227" if ox else "#3b3b3b")
    axc.set_ylim(window_m, 0)
    axc.set_xlim(0, 1)
    axc.set_xticks([])
    axc.set_ylabel("stratigraphic thickness (m)")
    axc.set_title("Synthetic column\n(gold = oxic sand,\ndark = anoxic mud/peat)",
                  fontsize=10)
    fig2.tight_layout()
    fig2.savefig(f"{outdir}/synthetic_column.png", dpi=130)

    # ---- Fig 3: sensitivity of switch period to p and mean T ----------------
    p_vals = np.linspace(0.05, 0.45, 40)
    depth_vals = np.linspace(4, 16, 40)
    P, D = np.meshgrid(p_vals, depth_vals)
    T = D / (p.aggradation_mm_yr / 1000.0)
    switch = T / (2.0 * P * (1.0 - P)) / 1e3   # kyr

    fig3, ax3 = plt.subplots(figsize=(8, 6))
    cf = ax3.contourf(P, D, switch, levels=20, cmap="viridis")
    cs = ax3.contour(P, D, switch, levels=[1, 2, 5, 10, 20],
                     colors="w", linewidths=0.8)
    ax3.clabel(cs, fmt="%d kyr")
    ax3.plot(p.capture_prob, p.channel_depth_m, "r*", ms=16,
             label="baseline")
    ax3.set_xlabel("capture probability  p  (belt width / plain width)")
    ax3.set_ylabel("channel depth (m)")
    ax3.set_title("Mean switch period (kyr)")
    fig3.colorbar(cf, label="kyr")
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig(f"{outdir}/sensitivity.png", dpi=130)

    print(f"\nFigures written to ./{outdir}/  "
          "(distributions.png, synthetic_column.png, sensitivity.png)")


# --------------------------------------------------------------------------- #
def main():
    p = Params()
    res = simulate_ensemble(p)
    ana = analytic_summary(p)
    print_summary(p, res, ana)
    make_plots(p, res)


if __name__ == "__main__":
    main()
