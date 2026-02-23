import logging
import os
import glob
import shutil
import time
import numpy as np
import h5py
from omegaconf import DictConfig
from omegaconf import OmegaConf
from typing import Tuple, Union, Dict

from classy import Class
import inflation21.py21cmfast as p21c
from inflation21.py21cmfast import cache_tools
from inflation21.py21cmfast.c_21cmfast import ffi
from astropy.cosmology import Planck18
import tools21cm as t2c

from inflation21.utils.separator import separator
from inflation21.utils.data_paths import get_data_path, get_noise_file_pattern


def pk_class(
    cosmo_params, setup, save_name=None
) -> Union[Tuple[np.ndarray, np.ndarray], Dict[str, float]]:
    "Calculate the matter power spectrum using CLASS."
    cosmology = Class()

    # Convert cosmo_params to dict
    cosmo_params_dict = OmegaConf.to_container(cosmo_params, resolve=True)
    cosmology.set(cosmo_params_dict)

    # Convert setup to dict and safely pop needed values
    setup_dict = OmegaConf.to_container(setup, resolve=True)
    k_min = setup_dict.pop("log_k_min")
    k_max = setup_dict.pop("log_k_max")
    n_k = setup_dict.pop("n_k")

    cosmology.set(setup_dict)
    cosmology.compute()

    k = np.logspace(k_min, k_max, n_k)
    pk = []
    h = cosmology.h()

    for k_val in k:
        pk.append(cosmology.pk(k_val * h, 0.0) * h**3)

    cosmo_for_twone = {
        "OMm": cosmology.Omega_m(),
        "OMb": cosmology.Omega_b(),
        "hlittle": cosmology.h(),
        "SIGMA_8": cosmology.sigma8(),
        "POWER_INDEX": cosmology.n_s(),
    }

    cosmology.empty()

    if save_name:
        save_pk(k, pk, save_name)
        return cosmo_for_twone
    else:
        return k, np.array(pk)


def cls_class(cosmo_params, setup) -> Dict[str, np.array]:
    """Calculate the C_l's using CLASS."""
    cosmology = Class()

    # Convert configs to dict
    cosmo_params_dict = OmegaConf.to_container(cosmo_params, resolve=True)
    setup_dict = OmegaConf.to_container(setup, resolve=True)
    # add halofit only here, problems in matter power spectrum
    cosmo_params_dict["non linear"] = "halofit"

    cosmology.set(cosmo_params_dict)

    # Remove unwanted keys
    keys_to_remove = ["log_k_min", "log_k_max", "n_k"]
    for key in keys_to_remove:
        setup_dict.pop(key, None)  # Use pop(key, None) in case key is missing

    cosmology.set(setup_dict)
    cosmology.compute()

    cls = cosmology.raw_cl(3000)
    cosmology.empty()

    return cls


def save_pk(k: np.array, pk: np.array, save_name: str) -> None:
    "Save the matter power spectrum to a file, which is read in by 21cmFAST."

    header = (
        f"# Matter power spectrum P(k) at redshift z=0\n"
        + f"# for k={k[0]} to {k[-1]} h/Mpc\n"
        + f"# number of wavenumbers equal to {len(k)}\n"
        + f"#    1:k (h/Mpc)              2:P (Mpc/h)^3  "
    )
    os.makedirs(os.path.dirname(save_name), exist_ok=True)
    np.savetxt(save_name, np.transpose([k, pk]), header=header)


def run_twone_lc(cosmo, params, name_ind: int = 0, save_dir: str = None) -> p21c.LightCone:
    """
    Run a 21cmFAST lightcone simulation with the given cosmological and parameter settings.
    """
    # Convert params and cosmo to dict
    cosmo_dict = cosmo
    params_dict = OmegaConf.to_container(params, resolve=True)

    cache_dir = f"{save_dir}/_caches/cache_{name_ind}"

    p21c.config["direc"] = cache_dir
    cache_tools.clear_cache(direc=cache_dir)

    try:
        pk_save_name = f"{cache_dir}/matterpower.dat"
        if not os.path.exists(pk_save_name):
            raise FileNotFoundError
        p21c.global_params.external_ps_path = ffi.new("char[]", bytes(pk_save_name, "utf-8"))
    except:
        logging.info(
            f"No power spectrum found from class. Using default parametrisation from 21cmFAST"
        )
        params_dict["user"]["POWER_SPECTRUM"] = 1

    if params_dict["user"]["POWER_SPECTRUM"] != 6:
        logging.info("Warning: Not using class power spectrum")

    user_params = p21c.UserParams(**params_dict["user"])
    cosmo_params = p21c.CosmoParams(**cosmo_dict)
    astro_params = p21c.AstroParams(**params_dict["astro"])

    cosmology = Planck18.clone(
        Om0=cosmo_dict["OMm"], Ob0=cosmo_dict["OMb"], H0=cosmo_dict["hlittle"] * 100
    )

    lcn = p21c.RectilinearLightconer.with_equal_redshift_slices(
        min_redshift=params_dict["redshifts"]["MIN"],
        max_redshift=params_dict["redshifts"]["MAX"],
        cosmo=cosmology,
        dz=params_dict["redshifts"]["DELTA"],
    )

    lightcone = p21c.run_lightcone(
        lightconer=lcn,
        global_quantities=("brightness_temp", "density", "xH_box"),
        cosmo_params=cosmo_params,
        astro_params=astro_params,
        user_params=user_params,
        flag_options=params_dict["flag_otions"],
        direc=cache_dir,
    )

    return lightcone


def find_free_name_index(save_dir: str) -> int:
    """Find a free index for saving simulation results."""
    cache_paths = f"{save_dir}/_caches"
    os.makedirs(cache_paths, exist_ok=True)
    time_stamp = time.time_ns()
    while True:
        if not os.path.exists(f"{cache_paths}/cache_{time_stamp}") and not os.path.exists(
            f"{save_dir}/run{time_stamp}.h5"
        ):
            os.makedirs(f"{cache_paths}/cache_{time_stamp}")
            return time_stamp
        time_stamp = time.time_ns()


def get_tau(lightcone: p21c.LightCone) -> float:
    redshifts = lightcone.node_redshifts[::-1]
    gxH = lightcone.global_xHI[::-1]
    tau = p21c.compute_tau(redshifts=redshifts, global_xHI=gxH)
    return tau


def get_brightness_temp(lightcone: p21c.LightCone) -> np.array:
    delta_tb = lightcone.brightness_temp
    return delta_tb


def get_redshifts(lightcone: p21c.LightCone) -> np.array:
    return lightcone.node_redshifts[::-1]


def save_data(
    save_name: str,
    parameters: Dict[str, float],
    k_value: np.array,
    pk: np.array,
    delta_tb: np.array,
    redshifts: np.array,
    cls: Dict[str, np.array],
    ps_21cm: np.ndarray,
    k_value_21cm: np.array,
    redshifts_21cm_ps: np.array,
) -> None:
    """Save the simulation data to an HDF5 file."""
    os.makedirs(os.path.dirname(save_name), exist_ok=True)
    with h5py.File(save_name, "w") as f:

        save_parameters = parameters.copy()
        # extract tau_reio and save it as a separate dataset
        # because it is derived
        f.create_dataset("tau_reio", data=save_parameters["tau_reio"])
        save_parameters.pop("tau_reio")

        param_keys = np.array(list(save_parameters.keys()), dtype="S")  # 'S' for string type
        param_values = np.array(list(save_parameters.values()))

        # Save them as two separate datasets
        f.create_dataset("parameter_keys", data=param_keys)
        f.create_dataset("parameter_values", data=param_values)

        # Save the other datasets
        f.create_dataset("k_value", data=k_value)
        f.create_dataset("pk", data=pk)
        f.create_dataset("delta_tb", data=delta_tb)
        f.create_dataset("redshifts", data=redshifts)

        # Save the cls dictionary as separate datasets
        for key, value in cls.items():
            f.create_dataset(f"cls_{key}", data=value)

        # Save the 21cm power spectrum data
        f.create_dataset("ps", data=ps_21cm)
        f.create_dataset("k_value_21cm", data=k_value_21cm)
        f.create_dataset("redshifts_21cm_ps", data=redshifts_21cm_ps)


def full_single_sim(
    run_params: dict, cosmo_params: dict, class_setup_params: dict, twone_params: dict
) -> None:
    """Run a single simulation, starting with class, then 21cmFAST. Add noise if specified."""

    logging.info("Starting simulation")
    save_dir = run_params["save_dir"]
    ind = find_free_name_index(save_dir)
    logging.info(f"Using index {ind}")
    cosmo_for_twone = pk_class(
        cosmo_params,
        class_setup_params,
        save_name=f"{save_dir}/_caches/cache_{ind}/matterpower.dat",
    )
    logging.info("Sampled Parameters:")
    logging.info({**cosmo_params, **twone_params["astro"]})
    lightcone = run_twone_lc(
        cosmo=cosmo_for_twone, params=twone_params, name_ind=ind, save_dir=save_dir
    )
    # lightcone = p21c.LightCone.read("lcs/lightcone_964.h5")
    logging.info(f"Lightcone produced")
    tau = get_tau(lightcone)
    delta_tb = get_brightness_temp(lightcone)
    redshifts = get_redshifts(lightcone)

    cosmo_params["tau_reio"] = tau
    k, pk = pk_class(cosmo_params=cosmo_params, setup=class_setup_params)
    cls = cls_class(cosmo_params=cosmo_params, setup=class_setup_params)
    ps_21cm, k_21cm, redshifts_21cm_ps = calc_ps_21cm(delta_tb, twone_params)
    save_name = f"{save_dir}/run{ind}.h5"
    os.makedirs(os.path.dirname(save_name), exist_ok=True)
    parameters = {**cosmo_params, **twone_params["astro"]}
    save_data(
        save_name,
        parameters,
        k,
        pk,
        delta_tb,
        redshifts,
        cls,
        ps_21cm,
        k_21cm,
        redshifts_21cm_ps,
    )
    shutil.rmtree(save_dir + "/_caches" + f"/cache_{ind}")
    logging.info(f"Successfully saved data to {save_name}")

    separator()
    if run_params["noise_level"] == "opt" or run_params["noise_level"] == "mod":
        redshifts_noise_calc = lightcone.lightcone_redshifts
        delta_tb_noise = add_noise(
            delta_tb,
            redshifts_noise_calc,
            redshifts,
            twone_params=twone_params,
            noise_level=run_params["noise_level"],
        )
        ps_21cm_noise, k_21cm_noise, redshifts_21cm_ps_noise = calc_ps_21cm(
            delta_tb_noise, twone_params
        )
        save_name = f"{run_params['save_dir_noise']}/run{ind}.h5"
        os.makedirs(os.path.dirname(save_name), exist_ok=True)
        ell_bin, cll_bin = average_cll(
            cls["tt"][2:],
            get_data_path("plik_lite_files"),
        )
        cls_noise = {"tt": cll_bin, "ell": ell_bin}
        save_data(
            save_name,
            parameters,
            k,
            pk,
            delta_tb_noise,
            redshifts,
            cls_noise,
            ps_21cm_noise,
            k_21cm_noise,
            redshifts_21cm_ps_noise,
        )
        logging.info(f"Successfully saved data with noise to {save_name}")
        separator()


def read_noise_files(noise_level="opt") -> list:
    """
    Read noise files based on the noise level specified in the parameters.
    """
    pattern = get_noise_file_pattern(noise_level)
    files = glob.glob(pattern)
    files.sort(reverse=True)
    return files


def add_noise(
    delta_tb: np.ndarray,
    redshifts: np.array,
    box_redshifts: np.array,
    twone_params: dict,
    noise_level: str = "opt",
) -> np.ndarray:
    """
    Add noise to the simulation.
    """
    logging.info("Create mock")
    box_len = np.array([])
    y = 0
    z = 0
    for x in range(len(delta_tb[0][0])):
        if redshifts[x] > (box_redshifts[y + 1] + box_redshifts[y]) / 2:
            box_len = np.append(box_len, x - z)
            y += 1
            z = x
    box_len = np.append(box_len, x - z + 1)
    y = 0
    delta_T_split = []
    for x in box_len:
        delta_T_split.append(delta_tb[:, :, int(y) : int(x + y)])
        y += x
    mock_lc = np.zeros(delta_tb.shape, dtype=np.float32)
    hii_dim = twone_params["user"]["HII_DIM"]
    box_len_setting = twone_params["user"]["BOX_LEN"]
    cell_size = box_len_setting / hii_dim
    k140 = np.fft.fftfreq(hii_dim, d=cell_size / 2.0 / np.pi)
    index1 = 0
    index2 = 0
    files = read_noise_files(noise_level=noise_level)
    for x in range(len(box_len)):
        with np.load(files[x]) as data:
            ks = data["ks"]
            T_errs = data["T_errs"]
        kbox = np.fft.rfftfreq(int(box_len[x]), d=cell_size / 2.0 / np.pi)
        volume = hii_dim * hii_dim * box_len[x] * cell_size**3
        err21a = np.random.normal(loc=0.0, scale=1.0, size=(hii_dim, hii_dim, int(box_len[x])))
        err21b = np.random.normal(loc=0.0, scale=1.0, size=(hii_dim, hii_dim, int(box_len[x])))
        deldel_T = np.fft.rfftn(delta_T_split[x], s=(hii_dim, hii_dim, int(box_len[x])))
        deldel_T_noise = np.zeros((hii_dim, hii_dim, int(box_len[x])), dtype=np.complex_)
        deldel_T_mock = np.zeros((hii_dim, hii_dim, int(box_len[x])), dtype=np.complex_)

        for n_x in range(hii_dim):
            for n_y in range(hii_dim):
                for n_z in range(int(box_len[x] / 2 + 1)):
                    k_mag = np.sqrt(k140[n_x] ** 2 + k140[n_y] ** 2 + kbox[n_z] ** 2)
                    err21 = np.interp(k_mag, ks, T_errs)

                    if k_mag:
                        deldel_T_noise[n_x, n_y, n_z] = np.sqrt(
                            np.pi * np.pi * volume / k_mag**3 * err21
                        ) * (err21a[n_x, n_y, n_z] + err21b[n_x, n_y, n_z] * 1j)
                    else:
                        deldel_T_noise[n_x, n_y, n_z] = 0

                    if err21 >= 1000:
                        deldel_T_mock[n_x, n_y, n_z] = 0
                    else:
                        deldel_T_mock[n_x, n_y, n_z] = (
                            deldel_T[n_x, n_y, n_z] + deldel_T_noise[n_x, n_y, n_z] / cell_size**3
                        )

        delta_T_mock = np.fft.irfftn(deldel_T_mock, s=(hii_dim, hii_dim, box_len[x]))
        index1 = index2
        index2 += delta_T_mock.shape[2]
        mock_lc[:, :, index1:index2] = delta_T_mock.astype(np.float32)
    return mock_lc


def average_cll(cll: np.array, noise_file: str) -> Tuple[np.array, np.array]:
    """
    Average the C_l's over bins defined in the noise file. Following plik lite.
    """
    T_cmb = 2.725e6  # microK
    with np.load(noise_file) as f:
        blmax = f["blmax"]
        blmin = f["blmin"]
        bweight = f["bweight"]
        ell = f["ell"]
    nbin = 215
    hl_shift = 28
    Cll_bin = np.zeros(nbin)
    for i in range(nbin):
        try:
            Cll_bin[i] = np.sum(
                cll[blmin[i] + hl_shift : blmax[i] + hl_shift + 1]
                * bweight[blmin[i] : blmax[i] + 1]
            )
        except:
            rest = cll[blmin[i] + hl_shift : blmax[i] + hl_shift + 1].shape[0]
            Cll_bin[i] = np.sum(
                cll[blmin[i] + hl_shift : blmax[i] + hl_shift + 1]
                * bweight[blmin[i] : blmin[i] + rest]
            )
    return ell, Cll_bin * T_cmb**2


def calc_ps_21cm(
    delta_tb: np.ndarray,
    twone_params: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate the 21cm power spectrum from the lightcone data.
    """
    bos_len = twone_params["user"]["BOX_LEN"]
    min_redshift = twone_params["redshifts"]["MIN"]
    max_redshift = twone_params["redshifts"]["MAX"]
    delta_z = twone_params["redshifts"]["DELTA"]
    n_bins = int((max_redshift - min_redshift) / delta_z) + 1
    n_chunks = 60
    k_bins = 15  # one more than the final number of bins
    redshifts = np.linspace(min_redshift, max_redshift, n_bins)
    ps = np.zeros((n_bins, k_bins))
    for i, z in enumerate(redshifts):
        ps[i], ks = calc_power_1d_21cm(delta_tb, redshifts, z, box_length=bos_len, k_bins=k_bins)
    ps_avg, red_mean = average_power_spectrum_21cm(ps, redshifts, n_bins=n_chunks)
    ks_avg = ks[1:]  # Exclude the zero mode
    ps_avg = ps_avg[:, 1:]  # Exclude the zero mode
    red_mean = red_mean[1:]  # Exclude the zero mode
    return ps_avg, ks_avg, red_mean


def calc_power_1d_21cm(delta_tb, redshifts, redshift_eval, box_length=200, k_bins=100):
    field = delta_tb[..., np.argmin(np.abs(redshifts - redshift_eval))]
    ps, ks = t2c.power_spectrum_1d(field, kbins=k_bins, box_dims=box_length)
    return ps, ks


def average_power_spectrum_21cm(ps, redshifts, n_bins=15):
    n = ps.shape[0] // n_bins
    ps_avg = np.zeros((n_bins, ps.shape[1]))
    red_mean = np.zeros(n_bins)
    for i in range(n_bins):
        ps_avg[i] = np.mean(ps[i * n : (i + 1) * n], axis=0)
        red_mean[i] = np.mean(redshifts[i * n : (i + 1) * n])
    return ps_avg, red_mean


def sample_parameters(params: dict) -> dict:
    sampled_params = {}
    for key, value in params["sampling"].items():
        if key == "Omega_b":
            sampled_params[key] = np.random.normal(value[0], value[1])
        else:
            sampled_params[key] = np.random.uniform(value[0], value[1])
    return sampled_params


def multiple_simulations(run_params: dict, setup: dict, twone_params: dict) -> None:
    for i in range(run_params["n_samples"]):
        separator()
        logging.info(f"{i+1} out of {run_params['n_samples']} Simulations started")
        separator()
        sampled_params = sample_parameters(run_params)
        # take the astro params out of the samples params dicd ant put them in the twone_params dict
        twone_params["astro"] = {
            key: sampled_params.pop(key)
            for key in ["HII_EFF_FACTOR", "ION_Tvir_MIN", "L_X", "NU_X_THRESH"]
        }
        full_single_sim(
            run_params=run_params,
            cosmo_params=sampled_params,
            class_setup_params=setup,
            twone_params=twone_params,
        )


def run_simulations(cfg: DictConfig) -> None:
    if cfg.run_params.n_samples > 0:
        multiple_simulations(cfg.run_params, cfg.class_setup, cfg.twone_params)
    else:
        full_single_sim(cfg.run_params, cfg.class_cosmo, cfg.class_setup, cfg.twone_params)
    logging.info("All simulations finished")
