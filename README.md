# fesom_icb_pism
An ESM-Tools plugin for tools for FESOM Icebergs + PISM

## Iceberg seeding options

Set in the `fesom` section of the runscript. All are optional; without them the
plugin seeds as before (prescribed power law, berg thickness min(sqrt(area), 250 m),
seeded volume = discharge every year). Options marked "per file" take one value
for all `disch_file` entries or a list in the same order.

| Option | Default | Meaning |
|---|---|---|
| `icb_calving_season` | `none` | Release days: `none` (all calve in the first step) or `discharge` (from the time axis of `disch_file`, e.g. monthly PISM output that was not time-averaged; the icebergs still carry the time mean). |
| `icb_seasonal_max_area` | `10` | With `discharge`: icebergs smaller than this [km²] follow the season of their basin, larger ones are released on any day. |
| `icb_leg_years` | off | Length of the FESOM leg in whole years, e.g. `"${general.nyear}"`. Each year of the leg then gets one year of discharge as icebergs, released in that year, with its own carry-over. Off, one year of discharge is released in the first year of the leg, whatever its length. Must match the leg esm_tools runs. |
| `icb_mesh_dir` | `mesh_dir` | Mesh the icebergs are placed on, if FESOM does not run on `mesh_dir` (e.g. a per-leg submesh). |
| `ibareamax` (per file) | `400` | Largest berg area [km²]. Observed Antarctic power law holds up to ~10,000 km². |
| `icb_max_berg_years` (per file) | off | Largest berg of a basin holds at most K years of its discharge. |
| `icb_carry_over` | on with `icb_size_from_ice`, else off | Carry seeded − discharge to the next year, per basin (`<couple dir>/icb_carry_over.json`). |
| `icb_size_from_ice` | `false` | Berg thickness and front type from PISM `thk`/`topg`; FESOM roll-over criterion. |
| `icb_geometry_file` (per file) | the discharge file | PISM file with `thk` and `topg` on the discharge grid. |
| `icb_draft` | `deep` with `icb_size_from_ice`, else `none` | Too-deep bergs: `deep` (nearest deep-enough element), `thin`, or `none`. Also works with the prescribed sizes. |
| `icb_deep_max_rings` | `10` | Search radius of `deep` in rings of neighbour elements. |
| `icb_length_thickness_ratio` | off | Grounded fronts: berg length ≤ ratio × front thickness. |

See `examples/awiesm_pism_icebergs.yaml` for an annotated runscript excerpt.

## Running the generator outside esm_runscripts

The same generator runs from the command line, for coupling scripts that call it
in a python environment of their own (one where pyfesom2 imports), e.g.

    python -s -m fesom_icb_pism.cli --disch latest_discharge.nc --basin basins.nc \
        --mesh-dir <mesh> --out-dir <couple dir> --year 1906 \
        --restart iceberg.restart.ISM --scaling 100,50,10,1,1,1 --cavities 1 \
        --draft deep --calving-season discharge

For a FESOM leg of several years add `--leg-years N` (and `--leapyear 1` if
FESOM runs with leap years). It writes the seven `icb_*.dat` files and
`num_non_melted_icb_file`; see
`python -m fesom_icb_pism.cli --help` for all options. `-s` keeps packages from
the user's `~/.local` out of the environment. The plugin step and the command
line share `fesom_icb_pism/generate.py`, which imports nothing from
esm_runscripts, and the plugin no longer imports pyfesom2 when esm_tools loads
it, only when icebergs are generated.
