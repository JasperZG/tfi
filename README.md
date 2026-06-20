# Oxic↔anoxic switching at a stationary delta-plain column
### Cherokee Group cyclothems, Osage County, Oklahoma

Two models estimate how often a fixed column of land in a delta flips between
**oxic** (under an active distributary channel) and **anoxic** (interdistributary
swamp / restricted marine) conditions.

## `model.py` — minimal stochastic core (validated)
Monte Carlo of avulsion as a point process at a fixed column. Avulsion interval
from the super-elevation criterion `T = channel_depth / aggradation_rate`; at
each avulsion the channel lands on the column with capture probability
`p = belt width / plain width`. Monte Carlo is cross-checked against closed-form
expectations (agreement ~10%).

Key result (baseline `p=0.15`, depth 8 m, aggradation 5 mm/yr):

| quantity | value |
|---|---|
| avulsion interval | ~1.6 kyr |
| oxic (channel) spell | ~1.8 kyr |
| anoxic (swamp) spell | ~8–12 kyr |
| **switch period** | **~7 kyr** |
| time spent oxic | ~15 % |

## `model_v2.py` — nested forward model (the full picture)
Adds the three things that make it realistic for the mid-continent cyclothems:

1. **Calibration** to the Bartlesville–Skinner deltaic system of the Cherokee
   Group (Desmoinesian): channel depth ~10 m, active aggradation ~5 mm/yr,
   capture `p≈0.15`. *Literature-informed estimates — swap in measured-section
   values via the `Params` dataclass for a specific interval.*
2. **Differential compaction** — peat→coal ×8, mud ×2.5, sand ×1.3, black
   shale ×3 — converting deposited sediment into a realistic *preserved* column.
3. **Glacioeustasy** — a 100 kyr (+ 400 kyr) Gondwanan-ice sea-level signal
   drives transgressive/regressive cyclothems. Water depth at the column slices
   a facies ladder: exposure→paleosol (oxic) → delta plain (avulsion flicker,
   oxic/anoxic) → prodelta mud → max-flooding black shale (anoxic).

This reproduces the **two nested timescales**:

| timescale | mechanism | period |
|---|---|---|
| fast | autogenic avulsion redox flicker | **~8 kyr** |
| slow | glacioeustatic cyclothem | **~100–140 kyr** |

The fast oxic/anoxic flicker is what the question asked for; it rides inside the
slow cyclothem envelope recorded by the same strata, ~1.5 orders of magnitude
apart.

## Run
```bash
pip install -r requirements.txt
python model.py        # core MC: histograms, synthetic column, sensitivity
python model_v2.py     # nested model: time series, compacted column, compaction
```
Figures are written to `./figures/`.

## Caveats
Order-of-magnitude / schematic. Absolute coal thickness is high (continuous peat
accumulation is not throttled); the *architecture* and the *timescale separation*
are the robust outputs. The least-constrained knob is `capture_prob` — pin it
with a belt-width / plain-width estimate for the target interval.
