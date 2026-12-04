"""
Build one leg's iceberg set from ice sheet discharge, independent of esm_tools.

Used by the plugin step prep_icebergs and by the command line entry
(python -m fesom_icb_pism.cli). Imports nothing from esm_runscripts, so it also
runs in a separate python environment, e.g. as a subprocess of a coupling
script.
"""

import os


def seed_from_date(year, month):
    """The random seed the plugin has always used: year and month as digits."""
    return int(f"{int(year)}{int(month)}")


def days_in_year(year, leapyear=True):
    """Length of a model year in days, with FESOM's leap year rule
    (include_fleapyear, Gregorian)."""
    year = int(year)
    leap = (year % 4 == 0 and year % 100 != 0) or year % 400 == 0
    return 366 if (leapyear and leap) else 365


def leg_years_plan(year, leg_years, leapyear=True):
    """
    (year, calving_day_offset, calving_day_span) for each year of a leg of
    leg_years whole years starting with year. The offset is the number of days
    before that year in the leg, the span the days its release season covers:
    the whole year, except the last day of the leg, which stays free because
    FESOM calves on istep > step_per_day * calving_day.
    """
    leg_years = int(leg_years)
    if leg_years < 1:
        raise ValueError(f"fesom_icb_pism: leg_years must be 1 or more, not {leg_years}")
    plan, offset = [], 0
    for k in range(leg_years):
        y = int(year) + k
        n = days_in_year(y, leapyear)
        plan.append((y, float(offset), float(n - 1 if k == leg_years - 1 else n)))
        offset += n
    return plan


def count_restart_icebergs(restart_file):
    """
    Number of icebergs carried over in an iceberg.restart.ISM (one per line),
    0 if there is no such file. FESOM reads this many records from the restart
    before the new ones (num_non_melted_icb_file).
    """
    if not restart_file or not os.path.isfile(restart_file):
        return 0
    with open(restart_file) as f:
        return sum(1 for line in f if line.strip())


def write_num_non_melted(num_file, n):
    with open(num_file, "w") as f:
        f.write(f"{int(n)}\n")


def _per_file(value, n, name):
    """
    One value per discharge file: a single value is used for all files, a list
    must be as long as the list of discharge files (same order).
    """
    if not isinstance(value, (list, tuple)):
        return [value] * n
    if len(value) != n:
        raise ValueError(
            f"fesom_icb_pism: {name} must be a single value or a list as long "
            f"as disch_file ({n})"
        )
    return list(value)


def generate_iceberg_set(
    disch_file,
    basin_file,
    mesh_dir,
    out_dir,
    restart_file="",
    *,
    year,
    seed,
    scaling_factor=(1, 1, 1, 1, 1, 1),
    domain="sh",
    ibareamax=400,
    max_berg_years=None,
    bcavities=False,
    abg=(0, 0, 0),
    input_type="pism",
    mesh_diag_file=None,
    geometry_file=None,
    size_from_ice=False,
    length_thickness_ratio=None,
    draft=None,
    deep_max_rings=10,
    carry_over=None,
    carry_file=None,
    calving_season=None,
    seasonal_max_area=10.0,
    leg_years=None,
    leapyear=True,
):
    """
    Write icb_{longitude,latitude,length,height,scaling,felem,calving_day}.dat
    into out_dir for the discharge in disch_file (one path or a list, one per
    ice sheet, with basin_file of the same shape). domain, ibareamax,
    max_berg_years and geometry_file take one value or one per file.
    Returns the number of iceberg records written.

    leg_years None: one year of discharge, released in the first year of the
    leg, whatever its length (as before). leg_years N: the leg is N whole
    years from year. Each year gets a set of its own (one year of discharge,
    its own seed and carry-over), released in that year, so the ocean gets the
    discharge rate in every year of the leg. The first year uses seed, the
    later ones seed_from_date(year, 1), the seed a leg starting in that year
    would use. leapyear follows FESOM's include_fleapyear.
    """
    from .icb_apply_distribution_functions import IcebergCalving

    if isinstance(disch_file, (list, tuple)) != isinstance(basin_file, (list, tuple)):
        raise ValueError(
            "fesom_icb_pism: disch_file and basin_file must both be lists "
            "or both be single paths"
        )
    if isinstance(disch_file, (list, tuple)):
        if len(disch_file) != len(basin_file):
            raise ValueError(
                "fesom_icb_pism: disch_file and basin_file need to be of same length"
            )
        disch_files, basin_files = list(disch_file), list(basin_file)
    else:
        disch_files, basin_files = [disch_file], [basin_file]

    n = len(disch_files)
    domains = _per_file(domain, n, "domain")
    geometry_files = _per_file(geometry_file, n, "icb_geometry_file")
    ibareamaxs = _per_file(ibareamax, n, "ibareamax")
    max_berg_yearss = _per_file(max_berg_years, n, "icb_max_berg_years")
    if carry_file is None:
        carry_file = os.path.join(out_dir, "icb_carry_over.json")

    if leg_years is None:
        plan = [(int(year) if year is not None else None, 0.0, 364.0)]
    else:
        plan = leg_years_plan(year, leg_years, leapyear)
        print(f" * leg of {len(plan)} year(s) from {plan[0][0]}, one iceberg set per year")

    print(f" * iceberg mesh: {mesh_dir}")
    print(" * use scaling factors ", list(scaling_factor))
    fmode = "w"
    for k, (yr, offset, span) in enumerate(plan):
        yseed = seed if k == 0 else seed_from_date(yr, 1)
        for dfile, bfile, dom, gfile, amax, kyears in zip(
            disch_files, basin_files, domains, geometry_files, ibareamaxs,
            max_berg_yearss,
        ):
            ib = IcebergCalving(
                dfile,
                mesh_dir,
                out_dir,
                bfile,
                restart_file,
                scaling_factor=list(scaling_factor),
                seed=yseed,
                ibareamax=amax,
                max_berg_years=kyears,
                domain=dom,
                bcavities=bcavities,
                abg=list(abg),
                input_type=input_type,
                mesh_diag_file=mesh_diag_file,
                geometry_file=gfile,
                size_from_ice=size_from_ice,
                length_thickness_ratio=length_thickness_ratio,
                draft=draft,
                deep_max_rings=deep_max_rings,
                carry_over=carry_over,
                carry_file=carry_file,
                year=yr,
                calving_season=calving_season,
                seasonal_max_area=seasonal_max_area,
                calving_day_offset=offset,
                calving_day_span=span,
            )
            ib.create_distribution()
            ib.generate_icebergs(fmode=fmode)
            fmode = "a"

    lon = os.path.join(out_dir, "icb_longitude.dat")
    with open(lon) as f:
        return sum(1 for line in f if line.strip())
