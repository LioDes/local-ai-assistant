# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- TOML configuration file (`configs/config.toml`), chosen with `-c/--config`. It is validated at startup: a missing section or key raises an error naming the file, and unknown keys or invalid values inside a section are rejected.
- Logging with the `logging` module: model load times, per-turn timings (STT, LLM, TTS), skipped turns and audio stream warnings go to stderr. `debug = true` switches to debug level; third-party libraries stay at warning level.
- The conversation is printed to stdout (`You:` and assistant lines), with a ready message and a quit message.
- A warning when a recording is cut at `max_rec_duration`.
- TTS text refinement (`TextToSpeech._refine_sentence`): strips Markdown formatting, unwraps `[label](url)` links, removes emojis and line-start bullets/rules, and turns em/en dashes into pauses before synthesis, while keeping the original formatting on stdout and in conversation history.
- Unit tests for the config loading and validation (`tests/test_config.py`) and TTS text refinement (`tests/test_synthesis.py`).

### Changed
- Settings moved from the top of `main()` to the config file.
- `debug` now sets the log level, instead of printing intermediate results.
- Audio stream status is logged as a warning instead of printed to stderr.

## [0.1.0] - 2026-12-13

First working version: a fully local voice assistant on macOS (Apple Silicon).

### Added
- Voice pipeline: microphone → speech-to-text (mlx-whisper) → LLM (mlx-lm, Qwen3-4B) → text-to-speech (Kokoro via mlx-audio) → speaker.
- Voice activity detection with Silero VAD (ONNX) and a state machine (hysteresis thresholds, pre-roll, end-of-speech silence, duration cap), so turns start and stop hands-free.
- Continuous conversation loop with history across turns, and a spoken stop request ("goodbye") to end it.
- Enter-key recording fallback (`use_vad = False`) for debugging.
- Validated, frozen configuration dataclasses for every component.
- Model warm-up at startup: models load before the first turn.
- Offline mode by default (`HF_HUB_OFFLINE=1`).
- `scripts/vad_live.py` for tuning the VAD on the live microphone.
- Unit tests for the VAD configuration and state machine (`uv run pytest`).
- Install smoke test for the TTS text front end (`tests/test_tts_frontend.py`): builds misaki's G2P and the eSpeak NG fallback without model weights, and fails if the spaCy English model is missing instead of letting misaki download it at runtime.
- CI on GitHub Actions: a clean `uv sync --locked` and the tests on a macOS (Apple Silicon) runner, offline (`HF_HUB_OFFLINE=1`).
- MIT license.

[Unreleased]: https://github.com/LioDes/local-ai-assistant/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/LioDes/local-ai-assistant/releases/tag/v0.1.0
