"""Unit tests for the VAD state machine and its configuration.

The FSM is tested without the model or a microphone: each chunk is filled with
its own index, so the chunks inside an emitted utterance can be read back.
"""
import numpy as np
import pytest

from local_ai_assistant.audio.vad import SILERO_CHUNK_SIZES, VADConfig, VADFSM, VADStatus

FS = 16000
CHUNK = SILERO_CHUNK_SIZES[FS]  # 512 samples = 32 ms
SPEECH = 0.9
SILENCE = 0.0
BETWEEN = 0.4  # between prob_down (0.3) and prob_up (0.5)


def make_config(**overrides) -> VADConfig:
    """Small config: n_up = 3, n_down = 5, pre-roll = 5, max = 32 chunks."""
    params = dict(
        prob_up=0.5,
        prob_down=0.3,
        time_chunk_ms=32,
        time_up_ms=96,
        time_down_ms=160,
        time_rolling_ms=160,
        max_rec_duration=1,
        fs=FS,
        debug=False,
    )
    params.update(overrides)
    return VADConfig(**params)


def chunk(i: int) -> np.ndarray:
    return np.full(CHUNK, i, dtype=np.float32)


def chunk_ids(audio: np.ndarray) -> list[int]:
    """Indices of the chunks an utterance is made of, in order."""
    return audio.reshape(-1, CHUNK)[:, 0].astype(int).tolist()


def run(fsm: VADFSM, probs: list[float], start: int = 0) -> list[tuple[int, np.ndarray]]:
    """Feed one chunk per probability; return (index, audio) for every emitted utterance."""
    outputs = []
    for i, prob in enumerate(probs, start):
        audio = fsm.process(chunk(i), prob)
        if audio is not None:
            outputs.append((i, audio))
    return outputs


# --- Configuration -----------------------------------------------------------

def test_derived_chunk_counts():
    fsm = VADFSM(make_config())
    assert fsm.n_up == 3
    assert fsm.n_down == 5
    assert fsm.rolling_window.maxlen == 5
    assert fsm.max_chunk == 32  # ceil(1000 ms / 32 ms)


@pytest.mark.parametrize(
    "overrides",
    [
        {"prob_up": 0.3, "prob_down": 0.5},  # reversed hysteresis
        {"prob_up": 1.0},                     # out of (0, 1)
        {"prob_down": 0.0},                   # out of (0, 1)
        {"fs": 44100},                        # unsupported by Silero
        {"time_chunk_ms": 30},                # not 512 samples at 16 kHz
        {"time_rolling_ms": 64},              # pre-roll shorter than the trigger
        {"time_down_ms": 0},
        {"max_rec_duration": 0},
    ],
)
def test_invalid_config_raises(overrides):
    with pytest.raises(ValueError):
        make_config(**overrides)


# --- State machine -----------------------------------------------------------

def test_silence_only_emits_nothing():
    fsm = VADFSM(make_config())
    assert run(fsm, [SILENCE] * 50) == []
    assert fsm.status == VADStatus.IDLE


def test_below_start_threshold_never_triggers():
    fsm = VADFSM(make_config())
    assert run(fsm, [BETWEEN] * 50) == []
    assert fsm.status == VADStatus.IDLE


def test_short_spike_is_ignored():
    fsm = VADFSM(make_config())
    assert run(fsm, [SILENCE] * 5 + [SPEECH] * 2 + [SILENCE] * 20) == []
    assert fsm.status == VADStatus.IDLE
    assert fsm.counter == 0


def test_utterance_includes_pre_roll_and_trailing_silence():
    fsm = VADFSM(make_config())
    # Chunks 0-5 silence, 6-9 speech (trigger on 8), 10-14 silence (end on 14).
    outputs = run(fsm, [SILENCE] * 6 + [SPEECH] * 4 + [SILENCE] * 5)

    assert len(outputs) == 1
    index, audio = outputs[0]
    assert index == 14
    # Pre-roll = the 5 chunks up to the trigger (4-8), then everything until the end.
    assert chunk_ids(audio) == list(range(4, 15))
    assert audio.ndim == 1
    assert audio.dtype == np.float32
    assert fsm.status == VADStatus.IDLE


def test_short_pause_stays_in_one_utterance():
    fsm = VADFSM(make_config())
    # Pause of 4 silent chunks (< n_down = 5) between two speech segments.
    probs = [SILENCE] * 6 + [SPEECH] * 4 + [SILENCE] * 4 + [SPEECH] * 3 + [SILENCE] * 5
    outputs = run(fsm, probs)

    assert len(outputs) == 1
    index, audio = outputs[0]
    assert index == 21
    assert chunk_ids(audio) == list(range(4, 22))  # pause included, no gaps


def test_hysteresis_zone_does_not_count_as_silence():
    fsm = VADFSM(make_config())
    # After the trigger, 10 chunks between the thresholds must not end the utterance.
    probs = [SILENCE] * 6 + [SPEECH] * 4 + [BETWEEN] * 10 + [SILENCE] * 5
    outputs = run(fsm, probs)

    assert len(outputs) == 1
    index, audio = outputs[0]
    assert index == 24
    assert chunk_ids(audio) == list(range(4, 25))


def test_continuous_speech_is_capped():
    fsm = VADFSM(make_config())
    outputs = run(fsm, [SPEECH] * 100)

    index, audio = outputs[0]
    # The cap triggers when len >= max_chunk, so an utterance holds max_chunk chunks.
    assert len(chunk_ids(audio)) == fsm.max_chunk
    assert chunk_ids(audio) == list(range(0, 32))
    assert index == 31
    # Speech continues: a new utterance starts right after the cut.
    assert chunk_ids(outputs[1][1])[0] == 32


def test_pre_roll_is_cleared_between_utterances():
    fsm = VADFSM(make_config())
    first = [SILENCE] * 6 + [SPEECH] * 4 + [SILENCE] * 5  # chunks 0-14, ends on 14
    second = [SPEECH] * 3 + [SILENCE] * 5                 # chunks 15-22, starts immediately
    outputs = run(fsm, first + second)

    assert len(outputs) == 2
    _, second_audio = outputs[1]
    # Without clearing, the pre-roll would still hold chunks 10-14 from the first utterance.
    assert chunk_ids(second_audio) == list(range(15, 23))
