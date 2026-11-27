"""training/config.py: presets are valid and fit the rest of the pipeline."""
import pytest

from agents.Group004.training.config import CONFIGS, Config, cpu_threads, get_config
from agents.Group004.training.trainer import Trainer


@pytest.mark.parametrize("name", list(CONFIGS))
def test_preset_builds_a_matching_trainer(name):
    cfg = CONFIGS[name]
    assert cfg.name == name
    t = Trainer(**cfg.net_config(), lr=cfg.lr, weight_decay=cfg.weight_decay, device="cpu")
    assert t.config == cfg.net_config()


def test_fields_coach_and_selfplay_read_exist():
    cfg = get_config("smoke5")
    for field in ("size", "channels", "blocks", "buffer_positions", "min_buffer", "epochs", "train_reuse",
                  "eval_every", "rounds", "sims", "temp_moves", "games_per_round"):
        assert hasattr(cfg, field), field


def test_overrides_and_errors():
    cfg = get_config("full11", sims=400)
    assert cfg.sims == 400 and CONFIGS["full11"].sims == 200
    with pytest.raises(KeyError):
        get_config("nope")
    with pytest.raises(KeyError):
        get_config("smoke5", simz=10)
    with pytest.raises(ValueError):
        get_config("smoke5", temp_moves=26)       # more than 5*5 cells
    with pytest.raises(ValueError):
        Config(name="x", min_buffer=10, buffer_positions=5)


def test_run_dir_and_threads():
    assert get_config("smoke5").run_dir.replace("\\", "/") == "runs/smoke5"
    assert get_config("smoke5", out_dir="/scratch/x").run_dir == "/scratch/x"
    assert cpu_threads() >= 1


def test_device_and_workers():
    assert get_config("smoke5").torch_device() == "cpu"
    assert get_config("full11").torch_device() in ("cpu", "cuda")
    assert get_config("full11", device="cuda").torch_device() == "cuda"
    with pytest.raises(ValueError):
        get_config("smoke5", device="gpu")
    # parallel self-play: 0 = auto (one worker per core), negative is invalid
    with pytest.raises(ValueError):
        get_config("smoke5", selfplay_workers=-1)
    assert get_config("smoke5").selfplay_procs() == 1
    assert get_config("smoke5", selfplay_workers=0).selfplay_procs() == cpu_threads()
    assert get_config("full11").selfplay_procs() == cpu_threads()
    assert get_config("full11", selfplay_workers=4).selfplay_procs() == 4


def test_fast_net_switch_defaults_off():
    """Fast self-play net switch: off in every preset unless turned on explicitly."""
    for name in CONFIGS:
        assert get_config(name).selfplay_fast_net is False, name
    assert get_config("full11_gpu", selfplay_fast_net=True).selfplay_fast_net is True


def test_set_parses_booleans_as_words():
    """--set field=false must give False (bool("false") would be True)."""
    from agents.Group004.training.coach import parse_overrides
    for word, expected in (("true", True), ("True", True), ("1", True), ("on", True), ("yes", True),
                           ("false", False), ("FALSE", False), ("0", False), ("off", False), ("no", False)):
        assert parse_overrides([f"selfplay_fast_net={word}"]) == {"selfplay_fast_net": expected}, word
    with pytest.raises(SystemExit):
        parse_overrides(["selfplay_fast_net=maybe"])
    assert parse_overrides(["sims=400", "device=cpu"]) == {"sims": 400, "device": "cpu"}   # others unchanged


def test_batched_selfplay_settings():
    """Batched (GPU) self-play: defaults keep the original behaviour; bad values are rejected."""
    cfg = get_config("full11")
    assert cfg.selfplay_device == "cpu" and cfg.concurrent_games == 1
    gpu = get_config("full11_gpu")
    assert gpu.selfplay_device == "cuda" and gpu.concurrent_games > 1 and gpu.device == "cuda"
    assert gpu.net_config() == cfg.net_config()        # same net: runs can resume across presets
    with pytest.raises(ValueError):
        get_config("smoke5", selfplay_device="gpu")
    with pytest.raises(ValueError):
        get_config("smoke5", concurrent_games=0)
