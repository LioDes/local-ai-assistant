"""Unit tests for loading the configuration from TOML and the CLI arguments.

Only the config dataclasses are built: no model is loaded and no audio device
is opened, so these tests are fast.
"""
import logging
import tomllib
from pathlib import Path

import pytest

from local_ai_assistant.audio.transcription import STTConfig
from local_ai_assistant.orchestrator import (
    DEFAULT_CONFIG_PATH,
    PACKAGE_LOGGER,
    create_config,
    parse_args,
    setup_logging,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Every section, with only the keys the file is meant to set
VALID_TOML = """\
debug = false
use_vad = true

[audio]
channels = 1
max_rec_duration = 45.5

[vad]
prob_up = 0.5
prob_down = 0.3
time_chunk_ms = 32
time_up_ms = 200
time_down_ms = 600
time_rolling_ms = 300

[stt]
model_path = "mlx-community/whisper-tiny-mlx"
language = "en"

[llm]
model_path = "mlx-community/Qwen3-4B-4bit"
max_tokens = 256
ai_name = "Test"
thinking = false
verbose = false

[tts]
tts_path = "mlx-community/Kokoro-82M-bf16"
language_code = "b"
voice = "bf_alice"
"""


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def edit(text: str, old: str, new: str) -> str:
    """Replace one exact line fragment, failing loudly if the fixture changed."""
    assert old in text, f"{old!r} not in the fixture"
    return text.replace(old, new, 1)


# --- create_config: valid files ---

def test_shipped_config_loads():
    config = create_config(REPO_ROOT / DEFAULT_CONFIG_PATH)
    assert config.stt.model_path
    assert config.llm.model_path


def test_derived_values_are_injected(tmp_path):
    config = create_config(write_config(tmp_path, VALID_TOML.replace("debug = false", "debug = true")))
    assert config.audio.fs_rec == STTConfig.fs
    assert config.vad.fs == STTConfig.fs
    assert config.vad.max_rec_duration == config.audio.max_rec_duration == 45.5
    assert config.debug is True


def test_values_are_read_from_the_file(tmp_path):
    config = create_config(write_config(tmp_path, VALID_TOML))
    assert config.use_vad is True
    assert config.audio.channels == 1
    assert config.vad.time_down_ms == 600
    assert config.llm.max_tokens == 256
    assert config.llm.ai_name == "Test"
    assert config.tts.voice == "bf_alice"


def test_path_can_be_a_string(tmp_path):
    config = create_config(str(write_config(tmp_path, VALID_TOML)))
    assert config.llm.ai_name == "Test"


# --- create_config: STT defaults and the "auto" sentinel ---

def test_language_auto_means_detection(tmp_path):
    text = edit(VALID_TOML, 'language = "en"', 'language = "auto"')
    assert create_config(write_config(tmp_path, text)).stt.language is None


def test_omitted_language_means_detection(tmp_path):
    text = edit(VALID_TOML, 'language = "en"\n', "")
    assert create_config(write_config(tmp_path, text)).stt.language is None


def test_omitted_verbose_is_none(tmp_path):
    assert create_config(write_config(tmp_path, VALID_TOML)).stt.verbose is None


# --- create_config: invalid files ---

def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_config(tmp_path / "missing.toml")


def test_invalid_toml_raises(tmp_path):
    with pytest.raises(tomllib.TOMLDecodeError):
        create_config(write_config(tmp_path, "debug = \n"))


@pytest.mark.parametrize("section", ["audio", "vad", "stt", "llm", "tts"])
def test_missing_section_raises(tmp_path, section):
    raw = tomllib.loads(VALID_TOML)
    start = VALID_TOML.index(f"[{section}]")
    end = VALID_TOML.find("\n[", start + 1)
    text = VALID_TOML[:start] + (VALID_TOML[end + 1:] if end != -1 else "")
    assert section in raw and section not in tomllib.loads(text)
    with pytest.raises(ValueError, match=rf"missing \[{section}\] section"):
        create_config(write_config(tmp_path, text))


@pytest.mark.parametrize("key", ["debug", "use_vad"])
def test_missing_top_level_key_raises(tmp_path, key):
    text = edit(VALID_TOML, f"{key} = ", f"# {key} = ")
    with pytest.raises(ValueError, match=f"missing top-level key '{key}'"):
        create_config(write_config(tmp_path, text))


def test_unknown_key_raises(tmp_path):
    text = edit(VALID_TOML, "max_tokens = 256", "max_tokens = 256\nmax_token = 256")
    with pytest.raises(TypeError, match="max_token"):
        create_config(write_config(tmp_path, text))


def test_unknown_top_level_key_raises(tmp_path):
    text = edit(VALID_TOML, "debug = false", "debug = false\nextra_key = true")
    with pytest.raises(ValueError, match="extra_key"):
        create_config(write_config(tmp_path, text))


@pytest.mark.parametrize("key", ["debug", "use_vad"])
def test_non_bool_top_level_key_raises(tmp_path, key):
    text = edit(VALID_TOML, f"{key} = ", f'{key} = "not_a_bool"  # ')
    with pytest.raises(ValueError, match=f"{key} must be a boolean"):
        create_config(write_config(tmp_path, text))


def test_missing_required_key_raises(tmp_path):
    text = edit(VALID_TOML, 'voice = "bf_alice"\n', "")
    with pytest.raises(TypeError, match="voice"):
        create_config(write_config(tmp_path, text))


@pytest.mark.parametrize(
    ("section_line", "derived"),
    [
        ("[audio]", "fs_rec = 16000"),
        ("[vad]", "fs = 16000"),
        ("[vad]", "max_rec_duration = 10"),
    ],
)
def test_derived_value_in_file_raises(tmp_path, section_line, derived):
    text = edit(VALID_TOML, section_line, f"{section_line}\n{derived}")
    with pytest.raises(TypeError, match="multiple values"):
        create_config(write_config(tmp_path, text))


def test_invalid_value_raises(tmp_path):
    text = edit(VALID_TOML, "prob_down = 0.3", "prob_down = 0.7")
    with pytest.raises(ValueError, match="prob_down"):
        create_config(write_config(tmp_path, text))


# --- parse_args ---

def test_parse_args_default():
    assert parse_args([]).config == DEFAULT_CONFIG_PATH


@pytest.mark.parametrize("flag", ["-c", "--config"])
def test_parse_args_config(flag):
    assert parse_args([flag, "other/file.toml"]).config == Path("other/file.toml")


def test_parse_args_unknown_argument_exits():
    with pytest.raises(SystemExit):
        parse_args(["--unknown"])


# --- setup_logging ---

@pytest.fixture
def restore_logging():
    """Undo setup_logging, so the other tests keep pytest's logging setup."""
    root = logging.getLogger()
    package = logging.getLogger(PACKAGE_LOGGER)
    saved = (root.level, root.handlers[:], package.level)
    yield
    root.setLevel(saved[0])
    root.handlers[:] = saved[1]
    package.setLevel(saved[2])


@pytest.mark.parametrize(("debug", "level"), [(True, logging.DEBUG), (False, logging.INFO)])
def test_setup_logging_sets_the_package_level(restore_logging, debug, level):
    setup_logging(debug=debug)
    assert logging.getLogger(PACKAGE_LOGGER).level == level


def test_setup_logging_keeps_libraries_at_warning(restore_logging):
    setup_logging(debug=True)
    assert not logging.getLogger("some_library").isEnabledFor(logging.INFO)
    assert logging.getLogger(f"{PACKAGE_LOGGER}.audio.vad").isEnabledFor(logging.DEBUG)
