import f90nml
import os

from esm_runscripts.namelists import Namelist

# generate does not import IcebergCalving (and with it pyfesom2) until it runs.
# esm_plugin_manager loads every installed esm_tools.plugins entry point at
# startup, for every setup, so a module-level import would pull pyfesom2 and its
# dependencies into every esm_runscripts call, icebergs on or off, and one of
# them failing to import would stop all of them.
from .generate import (
    count_restart_icebergs,
    generate_iceberg_set,
    seed_from_date,
    write_num_non_melted,
)


def prep_icebergs(config):
    if "fesom" in config["general"]["valid_model_names"]:
        if config["general"].get("with_icb", False) and config["fesom"].get(
            "use_icesheet_coupling", False
        ):
            # if not config["general"].get("iterative_coupling", False):
            config = update_icebergs(config)
            num_file = os.path.join(
                config["general"]["experiment_couple_dir"], "num_non_melted_icb_file"
            )
            icb_restart = (
                config["fesom"].get("restart_in_sources", {}).get("icb_restart_ISM")
                or ""
            )
            if (config["general"].get("run_number", 0) == 1) or (
                not os.path.exists(icb_restart)
            ):
                print("* either first year of simulation or icb_restart_ISM is missing")
                # always reset (was: only if the file did not exist). A stale
                # count from an earlier run would make ib_num larger than the
                # number of bergs FESOM can actually read.
                num_lines = 0
            else:
                num_lines = count_restart_icebergs(icb_restart)
            write_num_non_melted(num_file, num_lines)

        return config


def _plain(value):
    """
    Strip esm_tools' provenance wrapper from None values (YAML null becomes a
    NoneWithProvenance, for which ``is None`` is False), also inside lists.
    """
    if isinstance(value, type(None)):
        return None
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def _fget(config, key, default=None):
    return _plain(config["fesom"].get(key, default))


def _leg_years(config):
    """
    icb_leg_years (off by default): the FESOM leg in whole years. Set, every
    year of the leg gets one year of discharge as icebergs, released in that
    year; unset, one year of discharge is released in the first year of the
    leg, whatever its length. Checked against the leg esm_tools runs, so a
    mismatch stops here instead of seeding the wrong amount.
    """
    value = _fget(config, "icb_leg_years")
    if value in (None, "", False):
        return None
    n = int(value)
    general = config["general"]
    for key, want in (("nyear", n), ("nmonth", 0), ("nday", 0)):
        got = _plain(general.get(key))
        if got not in (None, "") and int(got) != want:
            raise ValueError(
                f"fesom_icb_pism: icb_leg_years = {n} needs a leg of {n} whole "
                f"years, but general.{key} = {got}"
            )
    return n


def _seed(config):
    date = config["general"]["current_date"]
    return seed_from_date(date.year, date.month)


def update_icebergs(config):
    if (
        config["general"].get("with_icb", False)
        and _fget(config, "update_icebergs", False)
        and config["general"]["run_number"] > 1
    ):
        print(" * starting update icebergs")

        engine = _fget(config, "icbgen_engine", "none")
        if engine not in (None, "none", "default"):
            raise ValueError(
                f"fesom_icb_pism: icbgen_engine '{engine}' is no longer supported; "
                "remove it from the runscript (only the default engine exists)"
            )

        disch_file = _fget(config, "disch_file", "")
        iceberg_dir = _fget(config, 
            "iceberg_dir", config["general"]["experiment_couple_dir"]
        )
        # The mesh the icebergs are placed on. Defaults to fesom.mesh_dir; a setup
        # whose FESOM runs on a different mesh (e.g. a submesh rebuilt each leg
        # from the ice sheet geometry) sets icb_mesh_dir to that one, since the
        # positions and element indices are only valid on the mesh FESOM reads.
        mesh_dir = _fget(config, "icb_mesh_dir") or config["fesom"]["mesh_dir"]
        print(f" * iceberg mesh: {mesh_dir}")
        basin_file = _fget(config, "basin_file", "")
        icb_restart_file = (
            _fget(config, "restart_in_sources", {}).get("icb_restart_ISM") or ""
        )
        scaling_factor = _fget(config, "scaling_factor", [1, 1, 1, 1, 1, 1])
        print(" * use scaling factors ", scaling_factor)
        bcavities = _fget(config, "use_cav", False)

        # calving input: "pism" (PISM discharge, default) or "fesom" (FESOM
        # cavity freshwater flux); mesh_diag_file defaults to
        # <mesh_dir>/fesom.mesh.diag.nc (only used for "fesom")
        input_type = _fget(config, "icb_input_type", "pism")
        mesh_diag_file = _fget(config, "mesh_diag_file")
        print(f" * icb_input_type = {input_type}")

        # berg thickness / size limit from the ice sheet geometry instead of
        # the prescribed 250 m / ibareamax (PISM input only). thk and topg are
        # read from icb_geometry_file (default: the discharge file).
        size_kw = dict(
            size_from_ice=_fget(config, "icb_size_from_ice", False),
            # optional size limit for grounded fronts (berg length <= ratio *
            # front thickness); default off: areas follow the observed power law
            length_thickness_ratio=_fget(config, 
                "icb_length_thickness_ratio"
            ),
            # "deep": seed in the nearest element deep enough for the draft,
            # "thin": make the berg thinner instead, "none": no check;
            # unset: "deep" with icb_size_from_ice, "none" otherwise
            draft=_fget(config, "icb_draft"),
            deep_max_rings=_fget(config, "icb_deep_max_rings", 10),
            # carry the difference between seeded volume and discharge to the
            # next year (berg sizes then follow the power law); default: on
            # with icb_size_from_ice, off otherwise
            carry_over=_fget(config, "icb_carry_over"),
            carry_file=os.path.join(
                config["general"]["experiment_couple_dir"], "icb_carry_over.json"
            ),
            year=config["general"]["current_date"].year,
            # release days: "none" (all 0, default) or "discharge" (from the
            # time axis of disch_file, e.g. monthly PISM output, for icebergs
            # smaller than icb_seasonal_max_area km2; larger ones on any day)
            calving_season=_fget(config, "icb_calving_season"),
            seasonal_max_area=_fget(config, "icb_seasonal_max_area", 10.0),
            # legs of several years: one iceberg set per year (opt-in)
            leg_years=_leg_years(config),
            leapyear=bool(_fget(config, "leapyear", False)),
        )
        # per disch_file: a single value for all files, or a list in the order
        # of disch_file (e.g. ibareamax: [10000, 400] for [sh, greenland]).
        # icb_max_berg_years: largest berg of a basin = at most this many years
        # of its discharge (use with a large ibareamax and carry-over).
        geometry_file = _fget(config, "icb_geometry_file")
        ibareamax = _fget(config, "ibareamax", 400)
        max_berg_years = _fget(config, "icb_max_berg_years")

        if _fget(config, "rotate", False):
            abg = [50, 15, -90]
        else:
            abg = [0, 0, 0]

        generate_iceberg_set(
            disch_file,
            basin_file,
            mesh_dir,
            iceberg_dir,
            icb_restart_file,
            scaling_factor=scaling_factor,
            seed=_seed(config),
            ibareamax=ibareamax,
            max_berg_years=max_berg_years,
            domain=_fget(config, "domain", "sh"),
            bcavities=bcavities,
            abg=abg,
            input_type=input_type,
            mesh_diag_file=mesh_diag_file,
            geometry_file=geometry_file,
            **size_kw,
        )
    return config


def apply_iceberg_calving_to_namelists(config):
    """
    Calculates new number of icebergs when icesheet coupling is turned on

    Relevant configuration entries:
    """
    if "fesom" in config["general"]["valid_model_names"] and config["fesom"].get(
        "with_icb", False
    ):
        # Get the fesom config namelist:
        nml = config["fesom"]["namelists"]["namelist.config"]
        # Get the current icebergs chapter or make a new empty one:
        icebergs = nml.get("icebergs", f90nml.namelist.Namelist())
        # Determine if icesheet coupling is enabled:
        if config["fesom"].get("use_icesheet_coupling", False):
            icebergs["use_icesheet_coupling"] = True
            if os.path.isfile(
                config["fesom"]["input_sources"]["num_non_melted_icb_file"]
            ):
                print(
                    " * using this file: ",
                    config["fesom"]["input_sources"]["num_non_melted_icb_file"],
                )
                with open(
                    config["fesom"]["input_sources"]["num_non_melted_icb_file"]
                    # config["fesom"]["iceberg_dir"] + "/num_non_melted_icb_file"
                ) as f:
                    ib_num_old = [
                        int(line.strip()) for line in f.readlines() if line.strip()
                    ][0]
            elif config["general"]["run_number"] == 1:
                ib_num_old = 0
            else:
                print("Something went wrong! Continue without old icebergs.")
                ib_num_old = 0

            print(" * iceberg_dir = ", config["fesom"].get("iceberg_dir"))
            with open(config["fesom"]["input_sources"].get("length")) as f:
                ib_num_new = sum(1 for _ in f)
            icebergs["ib_num"] = ib_num_old + ib_num_new
            nml["icebergs"] = icebergs

            config["fesom"] = Namelist.nmls_modify(config["fesom"])
            config["fesom"] = Namelist.nmls_finalize(
                config["fesom"], config["general"]["verbose"]
            )

    return config
