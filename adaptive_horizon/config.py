import math
import tomllib
from pathlib import Path


def load_config():
    """Load configuration from config.toml"""
    config_path = Path(__file__).parent.parent / "config.toml"

    with open(config_path, "rb") as f:
        return tomllib.load(f)


_config = load_config()

MODEL_DIR = Path(_config["paths"]["models_dir"])
EVAL_DIR = Path(_config["paths"]["eval_dir"])
LOSS_DIR = Path(_config["paths"]["loss_dir"])
ANALYSIS_DIR = Path(_config["paths"]["analysis_dir"])
DATA_DIR = Path(_config["paths"]["data_dir"])

DEVICE = _config["training"]["device"]
MAX_TRAIN_T = _config["training"]["max_train_T"]
EPOCHS = _config["training"]["epochs"]
BATCH_SIZE = _config["training"]["batch_size"]
OPTIMIZER = _config["training"]["optimizer"]
LEARNING_RATE = _config["training"]["learning_rate"]
WEIGHT_DECAY = _config["training"]["weight_decay"]
NUM_SEEDS = _config["training"]["num_seeds"]

DEFAULT_SYSTEM = _config["system"]["default_system"]
DT = _config["system"]["dt"]
INTEGRATION_DT = _config["system"]["integration_dt"]
BURN_IN_TIME = _config["system"]["burn_in_time"]
LORENZ96_DIMENSION = _config["lorenz96"]["dimension"]
LORENZ96_FORCING = _config["lorenz96"]["forcing"]

TRAJECTORY_STEPS = _config["trajectory"]["trajectory_steps"]
RANDOM_SEED = _config["trajectory"]["random_seed"]
TRAIN_FRACTION = _config["trajectory"]["train_fraction"]

LYAPUNOV_FRACTION = _config["training"]["lyapunov_fraction"]
SPREAD = _config["lyapunov-mean"]["spread"]

RHO = _config["weighted-loss"]["rho"]
TEMPERATURE = _config["weighted-loss"]["temperature"]
WEIGHT_FLOOR = _config["weighted-loss"]["weight_floor"]
ANCHOR_ALPHA = _config["weighted-loss"]["anchor_alpha"]

TRUNCATION_TOLERANCE = _config["error-truncation"]["tolerance"]
TRUNCATION_GROWTH = _config["error-truncation"].get("growth")
FSLE_KNEE_FRACTION = _config["error-truncation"]["fsle_knee_fraction"]
FSLE_FALLBACK_TOLERANCE = _config["error-truncation"]["fsle_fallback_tolerance"]
TRUNCATION_FSLE = None

VS_TOLERANCE = _config["validation-search"]["tolerance"]
VS_SMOOTHING_EPOCHS = _config["validation-search"]["smoothing_epochs"]
VS_STALL_PATIENCE = _config["validation-search"]["stall_patience"]
VS_STALL_MIN_DELTA = _config["validation-search"]["stall_min_delta"]
VS_MIN_STAGE_EPOCHS = _config["validation-search"]["min_stage_epochs"]
VS_MAX_STAGE_EPOCHS = _config["validation-search"]["max_stage_epochs"]

LAYER_WIDTHS = list(_config["model"]["layer_widths"])
SMALL_LAYER_WIDTHS = list(_config["model"]["small_layer_widths"])

NUM_BATCHES = _config["evaluation"]["num_batches"]
MAX_EVAL_T = _config["evaluation"]["max_eval_T"]

SIMULATION_STEPS = _config["analysis"]["simulation_steps"]

# Local Santa Fe laser recording; set from --data-path (never committed).
SANTAFE_DATA_PATH = None


def system_path(path, system_name=DEFAULT_SYSTEM):
    """Return a path rooted under the selected dynamical system."""
    path = Path(path)

    if system_name == DEFAULT_SYSTEM:
        return path

    parts = list(path.parts)
    if DEFAULT_SYSTEM in parts:
        parts[parts.index(DEFAULT_SYSTEM)] = system_name
        return Path(*parts)

    return path.parent / system_name / path.name


def resolve_burn_in_steps(dt=DT, burn_in_time=BURN_IN_TIME, burn_in_steps=None):
    """Return the burn-in length in steps (an explicit step count wins)."""
    if burn_in_steps is not None:
        return int(burn_in_steps)
    return math.ceil(burn_in_time / dt)
