# Running the workflow

This guide covers running one country (Kenya) on a single machine, and
setting up a new server to run the workflow with the SLURM executor. See
[`workflow-design.md`](../workflow-design.md) for what each step does.

## On one machine

The countries to analyse are set by `area.adm0` in `workflow/config.yaml`.
It's `["KEN"]` by default. Every HAZ that meets those countries is analysed
whole, and only the asset chunks reaching those HAZs are split. With
`area.adm0` set, the disconnection metrics use the roads within
`disconnection.area_buffer_m` of the countries, and count only their
population.

```bash
micromamba activate afjba
snakemake --profile profiles/local -n all     # dry run: check the plan
snakemake --profile profiles/local all
```

`profiles/local` uses 8 cores and 32 GB. To use more of a bigger machine,
override them, for example `--cores 32 --resources mem_mb=100000`.

To check the exposure before computing damages, run the split first:

```bash
snakemake --profile profiles/local all_splits    # asset pieces and exposure summaries
snakemake --profile profiles/local all           # damages, risk, QA, disconnection
```

To leave out the draft disconnection metrics, set `disconnection.enabled:
false`. Set `events.regions` to the JBA regions the area needs (R12 for
Kenya) to skip converting the event files of the others.

The `download_*` rules fetch population and urban centres from the JRC
(jeodpp.jrc.ec.europa.eu), and damage curves and costs from Zenodo.

### Rough size of a Kenya run

Estimated on 10 December 2026:

- about 515 jobs, taking 20–30 minutes on 8 cores, not counting the
  disconnection metrics, which haven't been timed
- 17 GB peak memory, in `prepare_haz`
- about 200 files kept, totalling 0.3–0.5 GB

Intermediate per-HAZ damage files go to `paths.scratch` and are removed once
gathered. Keep them with `--notemp`.

### Figures

Once `all` has finished, draw the figures for the area into
`data/processed/figures/`:

```bash
snakemake --profile profiles/local plots --allowed-rules plots plot_area plot_haz_correlation
```

`--allowed-rules` redraws only the figures from the outputs already there.
Without it, Snakemake may rerun upstream jobs whose inputs look newer, for
example after copying results from another machine, which changes file
times. Leave it out if the run outputs really are out of date.

## On a new server, with SLURM

### 1. Code and environment

```bash
git clone https://github.com/nismod/jba-flood-events.git
cd jba-flood-events
git checkout feat/scale        # until it is merged
micromamba env create -f environment.yml -y
micromamba activate afjba
pytest                         # synthetic-data tests, about a minute
```

Installing needs network access:

- GitHub, for snkit's prerelease branch. It builds a Rust kernel; `rust` is
  in `environment.yml`.
- PyPI, for `nismod-snail` and `snakemake-executor-plugin-slurm`.

`environment.yml` doesn't pin versions. It was last tested with snakemake
9.24, the SLURM plugin 2.8 and duckdb 2.0.

### 2. Data and paths

Put the data on a filesystem the compute nodes can read and write. The six
undefended flood maps alone are 563 GB. Copy `config.example.json` to
`config.json` and set:

- `incoming_data`: the JBA data as provided, and other raw inputs
- `data`: the working data, read and written by the workflow
- `scratch`: intermediate files. **On a cluster this must be a shared
  directory**, because a per-HAZ file is written on one node and gathered on
  another. Local disk is only right on a single machine.

### 3. The SLURM profile

In `profiles/slurm/config.yaml`, set `slurm_partition` and `slurm_account`
under `default-resources`. The profile already sets these:

- **Memory and threads:** taken from each rule's `resources` and `threads`.
  Jobs without a memory request get 4 GB.
- **Time limits:** `runtime` (minutes) for the long steps.
- **Grouping:** the per-HAZ `event_damages` jobs, a few seconds each, are
  grouped 10 to a submission.

The downloads and the `all` and `all_splits` targets are `localrules`, so
they run on the host that runs Snakemake. Run that on a login node, or
another node that can reach the internet. If the login node can't, download
the inputs first somewhere that can, and copy them in.

### 4. Try the executor on the synthetic dataset

This tests the cluster setup in a few minutes, with no real data. Use a
directory on the shared filesystem:

```bash
python -c "import sys; sys.path.insert(0, 'tests'); from conftest import make_dataset; make_dataset('/shared/jba-test')"
snakemake --profile profiles/slurm all \
    --configfile workflow/config.yaml /shared/jba-test/test_config.yaml \
    --config paths_file=/shared/jba-test/config.json
```

`make_dataset` writes the data, a `config.json` (with a scratch directory
under `/shared/jba-test`) and the test settings. The outputs should match
what `tests/test_workflow.py` checks.

### 5. Run the real data, in stages

```bash
snakemake --profile profiles/slurm -n all                   # dry run
snakemake --profile profiles/slurm --until select_area all  # shared setup, HAZ and chunk selection
snakemake --profile profiles/slurm all_splits               # split the selected chunks
snakemake --profile profiles/slurm all                      # damages, risk, QA, disconnection
```

Check `prepared/area/chunks.json` after `select_area`. It lists the selected
HAZs, their extent and the chunks to split. Check `qa/exposure_summary.csv`
after the split.

If a job is killed for memory, raise its `mem_mb`. Use the rule's `resources`
in the `Snakefile`, `resources.*_mem_mb` in `workflow/config.yaml`, or
`set-resources` in the profile. Measured peaks for Kenya:

| Rule | Peak memory |
|---|---|
| `prepare_haz` | 16.7 GB |
| `select_area` | 9.4 GB |
| `split_assets` | up to 3 GB with the area filter; 11 GB for a continent-wide layer without it |
| `event_damages` | up to 1.6 GB |
