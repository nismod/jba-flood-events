# jba-flood-events

Process JBA flood events for exposure analysis

## Setup

Requirements are Python and packages listed in `environment.yml`.

To set up an environment using [`micromamba`](https://mamba.readthedocs.io/en/latest/user_guide/micromamba.html):

```bash
micromamba env create -f environment.yml -y
```

To activate the environment:

```bash
micromamba activate afjba
```

See [`docs/running.md`](docs/running.md) to run the workflow for a country
on one machine, or to set up a new server and run it with SLURM.

## Data

The JBA Global Flood Model 2020 data (event sets, undefended flood maps,
defended areas and HAZ polygons) is on the SoGE server at
`/soge-home/projects/mistral/JBA_flood_datasets/global_2021`. Set
`paths.incoming_data` and `paths.data` in `config.json` to the incoming and
processed folders, and optionally `paths.scratch` to a directory for
intermediate files (default `{paths.data}/scratch`; local disk is fastest on
one machine). Set `area.adm0` in `workflow/config.yaml` to the countries to
analyse. `workflow/preprocess/` has the hand-run scripts that build
the processed inputs; the Snakefile downloads the rest (population, urban
centres, damage curves and costs). `tests/conftest.py` builds a small
synthetic dataset.

## Method notes

The method follows the JBA Global Flood Model 2020 technical report
(`global_2021/JBA_GlobalFloodModel2020TechnicalReport.pdf`; page numbers
below refer to it). The inputs are:

- river observation points (OPs), where event severity is recorded
- events: for the simulated set (`Sim`), 10,000 years of synthetic events in
  each of 16 independently modelled regions; for the observed set (`Obs`),
  historical events. Each event lists the return period (RP) at each OP it
  affects (OPs below RP 2 aren't listed).
- undefended river flood depth maps at RPs 20, 50, 100, 200, 500 and 1500
- hydrological accumulation zones (HAZs): sub-catchments within which an
  event's RP is taken to be uniform
- defended areas, each with a standard of protection (SoP) in years

### Event return period per HAZ

An OP inside a HAZ is linked to it. A HAZ with no OP inside takes the OP
nearest its boundary within 100 km; otherwise it isn't at risk (p.33-35).
The event RP for a HAZ is the geometric mean of the RPs of its OPs in that
event (p.35). The report doesn't say how OPs missing from an event should
count; here the mean is over the OPs present.

### Flood depth

Each asset is split on the flood map grid, and each piece takes the depths
of its cell. For a cell with mapped RPs $r_1 < \dots < r_n$ and depths
$d_1, \dots, d_n$, let $r_f$ be the first mapped RP with depth > 0. Flooding
starts at the onset RP $z$ (p.37, p.44):

- $z$ is the hazard onset return period (HORP, 11 years by default:
  `hazard.horp`) if $r_f = r_1$, the lowest mapped RP. JBA takes 11 as the
  mean of bank-full flow (RP 2) and the lowest map (RP 20).
- Otherwise $z$ is the mean of $r_f$ and the mapped RP below it, e.g. 35 for
  a cell first wet at RP 50.

The depth for an event with RP $r$ is interpolated linearly in $\log r$:

$$
d(r) = \left\lbrace
  \begin{array}{ l l }
    0 & \textrm{if } r \leq z \\
    d_l + \left( d_u - d_l \right) \dfrac{\log r - \log r_l}{\log r_u - \log r_l} & \textrm{if } r_l < r \leq r_u \\
    d_n & \textrm{if } r > r_n
  \end{array}
\right.
$$

where $r_u$ is the next mapped RP at or above $r$ and $r_l$ the one below,
except that in the first wet interval the lower point is $(z, 0)$.

### Defences

A piece inside a defended area takes the highest SoP of the areas covering
it. The defended view follows p.35-37:

- If the event RP is at or below the SoP, the defence holds: no flooding.
- Above the SoP, water overtops the defence. Its effective RP $r'$ is read
  from a flow growth curve, and the depth is interpolated at $r'$ as above,
  so an effective RP below the onset RP still gives no flooding.

JBA's growth curve is a Generalised Logistic distribution of annual maximum
flow, scaled so the median (2-year) flow has growth factor 1:
$x(T) = 1 + \frac{\beta}{k} \left( 1 - (T-1)^{-k} \right)$. The effective RP
is the one whose growth above the median equals the event's growth above the
SoP, $x(r') - 1 = x(r) - x(\textrm{SoP})$, which gives

$$
r' = 1 + \left( 1 + (r-1)^{-k} - (\textrm{SoP}-1)^{-k} \right)^{-1/k}
$$

$\beta$ cancels. The report doesn't publish the fitted parameters, so the
shape $k = -0.163$ (`defended.growth_curve_k`) was fitted to the report's
Table 3; it reproduces all ten of its examples to within about 2%. For
example, a 200-year flow behind a 50-year defence acts as a 12.5-year flow,
and behind a 100-year defence as a 5-year flow, which is below the onset RP,
so it floods nothing. SoPs below 2 years leave the RP unchanged.

The report notes that probabilistic defence failure isn't modelled (p.45),
and neither is it here.

### Damage and risk

Damage is the flooded size of each piece (length, area or count) times the
unit cost times the damage fraction at its depth, summed to the asset per HAZ
and admin-1 region. Unit costs and damage curves come from Nirandjan et
al. (2024), as chosen in `workflow/vulnerability_mapping.csv`.

Expected annual damage is the sum of `Sim` event damages over the 10,000
simulated years. Exceedance values are computed per JBA region, on the totals
of each simulated year (`start.year` in the event info files), because the
regions are modelled independently. See `workflow-design.md` for details.

### Not modelled

- Surface water (pluvial) flooding and rivers with catchments under
  500 km², which JBA models with separate surface water maps and OPs (p.19,
  p.37). Only river OPs and river maps are used, so losses are lower than in
  the full JBA model.
- Coast HAZs (`haz.exclude_types`).
- Defence failure below the SoP.

## Implementation

The continental transport workflow is the `Snakefile`; see
[`workflow-design.md`](workflow-design.md) for its inputs, outputs and method.
It uses the `jba_events` package in `src/` (installed by `environment.yml`, or
`pip install -e .`). Copy `config.example.json` to `config.json` and set the
data paths, then:

    snakemake --profile profiles/local all     # one machine
    snakemake --profile profiles/slurm all     # SLURM cluster  (see docs/running.md)
    pytest                                     # tests on synthetic data

## Acknowledgments

This research received funding from the FCDO Climate Compatible Growth Programme. The views
expressed here do not necessarily reflect the UK government's official policies.
