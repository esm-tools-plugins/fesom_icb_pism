"""
Command line entry: build one leg's iceberg set from ice sheet discharge.

    python -s -m fesom_icb_pism.cli --disch latest_discharge.nc \
        --basin basins.nc --mesh-dir <mesh> --out-dir <dir> --year 1906 \
        [--restart iceberg.restart.ISM] [--scaling 100,50,10,1,1,1] \
        [--cavities 1] [--draft deep] ...

The same generator as the plugin step prep_icebergs, for coupling scripts that
run it in a python environment of their own (e.g. the one that has pyfesom2)
instead of inside esm_runscripts. Options that take one value per ice sheet
(--disch, --basin, --domain, --ibareamax, --max-berg-years, --geometry-file)
are given once per ice sheet, in the same order; a single value applies to all.

Writes icb_{longitude,latitude,length,height,scaling,felem,calving_day}.dat and
num_non_melted_icb_file (the number of icebergs carried over in --restart) into
--out-dir.
"""

import argparse
import os
import sys

from .generate import (
    count_restart_icebergs,
    generate_iceberg_set,
    seed_from_date,
    write_num_non_melted,
)


def _one_or_list(values):
    if values is None:
        return None
    return values[0] if len(values) == 1 else values


def _none_or_float(s):
    return None if s.lower() in ("none", "null", "") else float(s)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m fesom_icb_pism.cli",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--disch", action="append", required=True,
                   help="discharge file (yearly mean PISM discharge), once per ice sheet")
    p.add_argument("--basin", action="append", required=True,
                   help="basin mask on the discharge grid, once per ice sheet")
    p.add_argument("--domain", action="append", default=None,
                   help="sh or greenland (power-law exponent), default sh")
    p.add_argument("--mesh-dir", required=True, help="FESOM mesh the icebergs are placed on")
    p.add_argument("--out-dir", required=True, help="where the icb_*.dat files go")
    p.add_argument("--restart", default="", help="iceberg.restart.ISM of the previous leg")
    p.add_argument("--year", type=int, required=True, help="model year of the leg")
    p.add_argument("--month", type=int, default=1, help="month the leg starts in (seed)")
    p.add_argument("--seed", type=int, default=None,
                   help="random seed (default: year and month as digits, as the plugin)")
    p.add_argument("--scaling", default="1,1,1,1,1,1",
                   help="icebergs per model iceberg in the size classes 0.1,1,10,100,1000 km2")
    p.add_argument("--cavities", type=int, choices=(0, 1), default=0,
                   help="1: do not seed under ice shelves (plugin option use_cav)")
    p.add_argument("--rotate", action="store_true",
                   help="mesh stored in rotated coordinates (Euler angles 50,15,-90)")
    p.add_argument("--ibareamax", action="append", type=float, default=None,
                   help="largest iceberg area [km2], default 400")
    p.add_argument("--max-berg-years", action="append", type=_none_or_float, default=None,
                   help="largest iceberg of a basin holds at most this many years of its discharge")
    p.add_argument("--carry-over", choices=("on", "off"), default=None,
                   help="carry seeded minus discharge to the next year (default: plugin default)")
    p.add_argument("--carry-file", default=None,
                   help="carry-over state, default <out-dir>/icb_carry_over.json")
    p.add_argument("--size-from-ice", action="store_true",
                   help="iceberg thickness and front type from PISM thk/topg")
    p.add_argument("--geometry-file", action="append", default=None,
                   help="PISM file with thk and topg on the discharge grid")
    p.add_argument("--length-thickness-ratio", type=float, default=None)
    p.add_argument("--draft", choices=("deep", "thin", "none"), default=None,
                   help="icebergs deeper than the water at their site (default: plugin default)")
    p.add_argument("--deep-max-rings", type=int, default=10)
    p.add_argument("--calving-season", choices=("none", "discharge"), default="none",
                   help="release days: none (all 0) or discharge (from the time axis of "
                        "the discharge file, e.g. monthly PISM output)")
    p.add_argument("--seasonal-max-area", type=float, default=10.0,
                   help="iceberg objects smaller than this [km2] follow the season, "
                        "larger ones are released on any day")
    p.add_argument("--leg-years", type=int, default=None,
                   help="length of the FESOM leg in whole years: one iceberg set per year, "
                        "released in that year (default: one year of discharge, released "
                        "in the first year of the leg)")
    p.add_argument("--leapyear", type=int, choices=(0, 1), default=1,
                   help="FESOM's include_fleapyear, for the day offsets of --leg-years")
    p.add_argument("--num-file", default=None,
                   help="where to write the carried-over count, default <out-dir>/num_non_melted_icb_file")
    a = p.parse_args(argv)

    for path, what in [(f, "discharge file") for f in a.disch] + \
                      [(f, "basin file") for f in a.basin] + [(a.mesh_dir, "mesh dir")]:
        if not os.path.exists(path):
            sys.exit(f"fesom_icb_pism.cli: missing {what}: {path}")

    os.makedirs(a.out_dir, exist_ok=True)
    carry = None if a.carry_over is None else (a.carry_over == "on")
    n = generate_iceberg_set(
        _one_or_list(a.disch),
        _one_or_list(a.basin),
        a.mesh_dir,
        a.out_dir,
        a.restart,
        year=a.year,
        seed=a.seed if a.seed is not None else seed_from_date(a.year, a.month),
        scaling_factor=[int(s) for s in a.scaling.split(",")],
        domain=_one_or_list(a.domain) or "sh",
        ibareamax=_one_or_list(a.ibareamax) or 400,
        max_berg_years=_one_or_list(a.max_berg_years),
        bcavities=bool(a.cavities),
        abg=[50, 15, -90] if a.rotate else [0, 0, 0],
        geometry_file=_one_or_list(a.geometry_file),
        size_from_ice=a.size_from_ice,
        length_thickness_ratio=a.length_thickness_ratio,
        draft=a.draft,
        deep_max_rings=a.deep_max_rings,
        carry_over=carry,
        carry_file=a.carry_file,
        calving_season=a.calving_season,
        seasonal_max_area=a.seasonal_max_area,
        leg_years=a.leg_years,
        leapyear=bool(a.leapyear),
    )

    carried = count_restart_icebergs(a.restart)
    write_num_non_melted(a.num_file or os.path.join(a.out_dir, "num_non_melted_icb_file"),
                         carried)
    print(f" * generated {n} icebergs ({carried} carried over) -> {a.out_dir}")


if __name__ == "__main__":
    main()
