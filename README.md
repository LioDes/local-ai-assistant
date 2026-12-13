# Local AI Assistant
A fully local voice assistant for Apple Silicon: you speak, it answers out loud, and every model runs on a 16 GB MacBook with no network connection once the models are downloaded.

## Introduction
This repo contains an application for a local AI assistant that answers spoken questions from the user. After installation and start of the application, the user is able to have discussion with the assistant and quit the application after requesting it.

This application is developed to be fully offline (except future addition of remote tools such as weather API calls, etc) and no data are sent online (this was tested by disconnecting the computer from the internet during a run and by setting the `HF_HUB_OFFLINE=1` flag and no network calls into the code).

## Features
The different functionalities of the current version are the following:
- Voice activity detection: a VAD detects when the user starts and stops speaking, automatically starting and stopping each turn
- Conversation: the assistant keeps track of the conversation within a session
- End of conversation spotting: the assistant recognises when the user wishes to end the conversation (goodbye detection) and stops the program
- Local usage: the assistant runs fully offline once the models are downloaded

## How it works

``` mermaid
flowchart LR
    MIC([Microphone]) --> VAD["VAD<br/>Silero · ONNX, CPU"]
    VAD -->|utterance| STT["STT<br/>Whisper · mlx-whisper"]
    STT -->|text| LLM["LLM<br/>Qwen3-4B · mlx-lm"]
    LLM -->|answer| TTS["TTS<br/>Kokoro · mlx-audio"]
    TTS --> SPK([Speaker, mic closed])
    SPK -.->|next turn| MIC
    STT -.->|empty| MIC
    LLM -.->|stop request| END([Goodbye, exit])
```

### Modules
Each stage lives in its own module, with a frozen config dataclass validated at startup.

- **`orchestrator.py`**: `Orchestrator` runs the conversation loop, calling each stage in turn until a stop request or Ctrl+C.
- **`audio/sound.py`**: `AudioHandler` records the microphone at 16 kHz in 32 ms chunks and plays answers back (`sounddevice`).
- **`audio/vad.py`**: Silero VAD (ONNX, CPU) scores each chunk; `VADFSM` turns those scores into utterances (hysteresis + pre-roll).
- **`audio/transcription.py`**: `SpeechToText` transcribes an utterance with Whisper (`mlx-whisper`).
- **`llm.py`**: `LargeLanguageModel` answers with Qwen3-4B (`mlx-lm`), keeps the conversation history and detects stop requests.
- **`audio/synthesis.py`**: `TextToSpeech` speaks the answer with Kokoro (`mlx-audio`), at the model's own sample rate (24 kHz).

Class and method details are in the docstrings.

## Design notes
### LLM Choice: Qwen3-4B, 4-bit
- **Model choice:** This model comes from a well known family, picked based on experience and without further investigation. This choice was made to get a working pipeline as soon as possible.
- **Quantization choice:** This model (combined with the other models) leads to a total memory occupation of approximately 4GB of RAM (~2.1 GB for Qwen alone). With the current hardware at 16GB (shared RAM), this gives enough room for growing history, KV caching, and future evolution of the application. It is easier to increase the model's size for better performances rather than decrease it and risk a loss of performance in the model.
- **Easy to interface:** A model path specifies the model, which makes it easier to change. As long as another model has the possibility of tool choice, thinking disabling and a possible change in the chat template, then it can be used to replace the current model.
- **Possible reason for model change:** If this model chooses wrongly the tools or does not pass the evaluation developed in the next steps, it might be a good moment to evaluate other LLM family or size.

### Framework Choice: MLX
- MLX is used as the framework for Speech-To-Text (STT), LLM and Text-To-Speech (TTS).
- This framework is chosen because it integrates well with Apple hardware, and is unified across these three steps of the application.
- llama.cpp and whisper.cpp were set aside. They were more complicated to set up than MLX for fast prototyping in the view of fast prototyping.
- Using MLX makes the solution tied to Apple Silicon for the moment, but now it has a CUDA backend on Linux. This makes the portability to Linux possible, but needs to be verified.

### Abstraction of the MLX framework calls:
- **Reason:** In case the framework needs to be changed or added
- One class was implemented per stage, leading to the orchestrator never calling this directly:
```python
# For STT
text, language = self.stt_handler.transcribe(recording)

# LLM - Generation
answer = self.llm_handler.generate_answer(text)
# LLM - Stop detection
stop_conversation = self.llm_handler.is_stop_request(answer)

# TTS
audio = self.tts_handler.synthesise_audio(answer)
```

### Conversation end (stop detection)
- Implementation: the system prompt requires the LLM to answer with a fixed string (`close_conversation`) as an answer when it detects that the user asks for exiting the conversation.
- A dedicated check function `is_stop_request` checks if the stop word is in the answer and auto-generates the answer that the TTS has to generate and that the audio handler will play before the program is stopped.
- **Why:** no separate intent classifier, and the model handles any phrasing ("that's all", "bye", "stop").
- **Trade-off:** it relies on the model following the instruction exactly. A missed stop keeps the conversation going, and Ctrl+C still works. The evaluation suite should measure how often it fails.
- Once the tools are implemented, the exit will be moved to a tool that the LLM can choose, which will trigger the end of the conversation.

### VAD
- Silero VAD in ONNX format
  - Choice behind ONNX format: portability of the VAD in case the application will be supported in Linux was one of the main factors to decide for the usage of the ONNX format.
  - ONNX means CPU inference through onnxruntime, not a lighter install: `vad.py` still converts each chunk with `torch.from_numpy`, and torch stays a dependency anyway (needed by `mlx-whisper`, `silero-vad` and misaki's spaCy pipeline).
  - **Why this choice:** This model was chosen over an alternative like WebRTC VAD because it is more accurate although heavier. It also runs on CPU, so it doesn't compete with MLX models on the GPU, and works on Linux too, for later portability
- VAD as a separate state machine (`VADFSM`)
  - No audio I/O and no inference, so it can be unit-tested using the tests available [here](tests/test_vad.py)
  - Hysteresis (`prob_up` > `prob_down`) avoids flickering at the threshold; the pre-roll keeps the start of speech

### Audio handling
- Recording uses a callback `InputStream`, not `sd.rec`
  - `sd.rec` preallocates an uninitialised buffer; trimming it returned unwritten (NaN) samples once models were loaded
  - Full write-up: [NaN in recording](docs/investigations/nan-in-recording.md)
- Mic closed during playback
  - The stream closes once an utterance is captured, so the assistant doesn't hear itself
  - **Trade-off:** This means that it is not possible to barge-in, and therefore stop the model in the middle of its answer. To improve that, microphone stream should be open during generation, but additional processing to the input should be applied, especially echo-cancellation to remove the audio generated by the assistant to be picked up and used by the VAD.
- Sample rates owned by the models
  - Recording rate from Whisper (`SAMPLE_RATE`), playback rate from the loaded TTS model
  - Avoids hardcoded values drifting out of sync

### Others
- Offline by default 
  - `HF_HUB_OFFLINE=1` by default to make sure the application does not connect to HuggingFace upon start and stays offline on runtime.
  - **Limitation:** If the models are not downloaded upon installation, the application will crash and exit.
- Models warmed up at startup
  - Because `mlx_whisper`, `mlx_lm` and `mlx_audio` perform a lazy init, the models are only loaded once the first inference is asked from them. This leads to a slower first iteration.
  - Once the models are loaded, the inference times are expected to stay the same.
  - Exact difference has not been measured, but will be part of the evaluation in the following version. 
- Frozen, validated config dataclasses
  - Invalid settings fail at startup, not mid-conversation

## Requirements
- macOS on Apple Silicon (MLX). Tested on a MacBook Pro M5 with 16 GB of RAM on macOS 26.
- Python 3.12 (tested; later versions may work), and [uv](https://docs.astral.sh/uv/)
- A microphone and speakers. Headphones are recommended (the microphone is closed during playback, but there is no barge-in).
- About 4 GB of disk space for the models (Whisper large-v3-turbo 1.5 GB, Qwen3-4B 4-bit 2.1 GB, Kokoro 0.3 GB)

## Installation
```bash
git clone https://github.com/LioDes/local-ai-assistant.git   # or git@github.com:LioDes/local-ai-assistant.git with SSH
cd local-ai-assistant
uv sync
```
`uv sync` creates `.venv` with the runtime dependencies and the `dev` group (pytest), pinned by `uv.lock`. It includes the spaCy English model used by Kokoro's phonemizer, so nothing is downloaded at runtime.

## Downloading the models
The package sets `HF_HUB_OFFLINE=1` when it is imported (`src/local_ai_assistant/__init__.py`), so the assistant never downloads anything at runtime. Download the models once beforehand:

```bash
uv run hf download mlx-community/whisper-large-v3-turbo
uv run hf download mlx-community/Qwen3-4B-4bit
uv run hf download mlx-community/Kokoro-82M-bf16
```

The models go to the Hugging Face cache (`~/.cache/huggingface/hub`, or `$HF_HOME/hub` if set). Silero VAD ships inside the `silero-vad` package and needs no download.

## Usage
```bash
uv run run-agent
```
- The models load and warm up first, which takes a few seconds; then the assistant greets you.
- Speak whenever you like. A short pause (600 ms by default) ends your turn, and the assistant answers out loud.
- The conversation keeps its history until you leave: say "goodbye" (or ask to stop), or press Ctrl+C.
- Progress is printed as `[INFO]` lines; set `debug = True` to also see the transcription, the generated text and audio statistics.

**Push-to-talk fallback:** with `use_vad = False`, you press Enter to start and stop each recording instead of relying on voice detection. It is kept for debugging.

## Configuration
For now, the settings live at the top of `main()` in `src/local_ai_assistant/orchestrator.py` (they will move to a config file). Each component validates its settings at startup.

| Setting | Default | Meaning |
|---|---|---|
| `use_vad` | `True` | Voice detection (`True`) or push-to-talk with Enter (`False`) |
| `debug` | `False` | Print intermediate results at each step |
| `stt_path` | `mlx-community/whisper-large-v3-turbo` | Whisper model (`mlx-community/whisper-tiny-mlx` also works, faster but less accurate) |
| `stt_language` | `"en"` | Language spoken; `None` for automatic detection |
| `llm_path` | `mlx-community/Qwen3-4B-4bit` | Language model |
| `ai_name` | `"Hubert"` | Assistant name, used in the system prompt |
| `max_tokens` | `1024` | Maximum length of an answer, in tokens |
| `enable_thinking` | `False` | Qwen3 reasoning mode |
| `tts_path` | `mlx-community/Kokoro-82M-bf16` | Kokoro model |
| `tts_language_code`, `tts_voice` | `"b"`, `"bf_alice"` | Kokoro language (`b` = British English) and voice; the voice must start with the language code |
| `prob_up`, `prob_down` | `0.5`, `0.3` | VAD thresholds to enter and leave speech (hysteresis) |
| `time_up_ms` | `200` | Continuous speech needed to start a turn; shorter sounds are ignored |
| `time_down_ms` | `600` | Silence that ends a turn |
| `time_rolling_ms` | `300` | Audio kept from before the speech was detected, so the first word isn't cut |
| `max_rec_duration` | `60` | Maximum length of a turn, in seconds |

To tune the VAD thresholds and durations on your own microphone and room, use the live check below.

## Development
```bash
uv run pytest                       # unit tests
uv run python scripts/vad_live.py   # live VAD check on the microphone (Ctrl+C to stop)
```
- The tests cover the VAD settings validation and the VAD state machine, plus a smoke test of the TTS text front end (misaki's phonemizer and eSpeak NG), which checks that the install works offline. They need no model weights and no microphone.
- `scripts/vad_live.py` prints each chunk's speech probability, the state machine's state and each detected utterance. Its settings are at the top of the script.

Project layout:
```
src/local_ai_assistant/
├── __init__.py        # sets HF_HUB_OFFLINE=1
├── orchestrator.py    # the conversation loop, and main() (run-agent)
├── llm.py             # language model and conversation history
└── audio/
    ├── sound.py           # microphone recording and playback
    ├── vad.py             # Silero VAD and the state machine that cuts utterances
    ├── transcription.py   # speech-to-text (Whisper)
    └── synthesis.py       # text-to-speech (Kokoro)
scripts/vad_live.py    # live VAD tuning
tests/
├── test_vad.py            # VAD unit tests
└── test_tts_frontend.py   # install smoke test for the TTS text front end
```

## Known limitations
- macOS / MLX only: The current system only runs on macOS with Apple Silicon. Linux and further GPUs are planned in future development phase of the repo. MLX now supports CUDA backend, but this has not been tested on a Linux machine.
- No barge-in: the user cannot interrupt the assistant while it is speaking. This feature is also planned for future releases.
- Whole-answer TTS (no streaming yet): The assistant first generates the whole answer before generating the corresponding audio. This increases the latency (as the answer length grows) and is among the issues that will be solved in the [following release](#phase-3---the-assistant-feels-more-elaborate).
- Potential RAM limitation: History grows without limit within a session, leading to either an application crash or exceeding Qwen's context window. Latency increases with the conversation until one of two issues occurs.
- Limited robustness to ambient noise: Noise can still trigger a turn, especially with ambient sound (depending on the directionality and other characteristics of the microphone)
- Symbols in the generated text are sent to the TTS module, leading to the AI assistant describing stars, asterisk, etc. This will be solved in the [next release](#phase-2---the-assistant-can-do-things) of the assistant.
- The application is English-only at the moment, even if it is possible to switch the languages in the configurations.
- The application has a manual start (no wake-word), making the user restart a conversation manually each time a conversation is desired.

## Roadmap
### Phase 1 - Basic pipeline (v0.1)
- [x] Minimal working version (audio recorder, Whisper, Qwen, Kokoro, audio player) for a single iteration, this ensures that the iteration works upon manual start and stop
- [x] Conversation history, and go from a single iteration to a continuous conversation
- [x] VAD added and the user does not need to Push-To-Talk anymore
- [x] End of conversation spotting, the LLM detects if the user wishes to stop the conversation, and returns a stop flag to quit the program

### Phase 2 - The assistant can do things
- [ ] Change `print` for `logging` and `config` improvements (`chore/config-logging`): use a `.env` and a `config.toml` file and `logging` instead of `print`. Tools will need config and API keys, so this comes first.
- [ ] Strip symbols from the generated output before TTS.
- [ ] First tools calling (`feature/tool-calling`): a tool registry, parsing Qwen3's tool calls, and the call → result → answer loop, with one trivial local tool such as the time. Dedicated tests and evaluation should be added (tool choice, etc)
- [ ] Latency instrumentation (`feature/latency-instrumentation`): time to first audio, per-stage timings and LLM tokens/s, logged per turn, so every later change is measured.
- [ ] Evaluation suite: Run and keep an evaluation and comparison of the different LLMs (Qwen, Gemma and Mistral at ~4B) that could be used in this application and choose if Qwen should be kept or not. This should be run at this moment, because tool-calling reliability is the criterion that matters most from here on. The other steps (VAD, STT, TTS, etc) should also be evaluated at this moment.
- [ ] Obsidian memory (`feature/obsidian-memory`): The tool logs important memories in Obsidian vault and is able to read its memory and keep the previous important points across conversations.

### Phase 3 - The assistant feels more elaborate
- [ ] Streaming playback (`feature/streaming`): The audio is generated after a few sentences have been generated and before the end of the generation to lower the latency in answer generation. Designed against Qwen3's tool-call format, so tool calls are caught before speaking.
- [ ] First online tools (`feature/online-tools`): weather and search, behind a flag and off by default.
- [ ] Wake-word spotting (`feature/wake-word`): always listening, and a conversation starts only on the wake word, with the history reset between conversations. It stops the conversation with the stop word and returns to the state where it looks for the wake word. It builds on the VAD.
- [ ] Possibility of barging-in, i.e. interrupting the assistant while it speaks (`feature/interrupt-assistant`). It needs both streaming playback and an open mic. It is the hardest item on the list because echo cancellation might become necessary. However, if the user were to use more directional microphones (like earbuds microphone with better own voice pickup) while still playing the answer on the loudspeaker, this step could be implemented without needing the echo cancellation first.

### Backlog (version not decided or not planned yet)
These items are not sorted by importance. They are mainly ideas of improvements that have been parked and not necessarily investigated. This list might change based on the evolution of the application or the complexity of these tasks:
- [ ] Voice blending, which only touches synthesis.
- [ ] Whisper's `no_speech_prob` guard against noise turns.
- [ ] A UI: once the behaviour is stable, so the interface wraps something settled.
- [ ] Language detection restricted to the allowed languages, if misdetections show up.
- [ ] Experiment with Gemma 3n (it supports direct audio input), which could replace STT + LLM, so it affects the architecture.
- [ ] Linux portability and pinned model revisions.

## AI assistance
This project was built with an AI coding assistant (Claude, through Claude Code), used mainly as a reviewer and for well-scoped supporting work. The design decisions are mine but challenged by Claude Code.
- **Written by me:** 
  - the architecture and the pipeline code (in pair-programming sessions) in `src/`, the VAD state machine, 
  - the How it works, Design notes and Roadmap sections of this README.
- **Generated with AI, then reviewed and edited by me (if necessary):** 
  - the Requirements, Installation, Downloading the models, Usage, Configuration, Development and License sections of this README
  - the tests (`tests/test_tts_frontend.py`, `tests/test_vad.py`)
  - the investigation of the NaN recording bug document
- **AI as a reviewer:** code and documentation reviews, and discussing the roadmap and its trade-offs.

## License
This project's code is released under the MIT License, see [`LICENSE`](LICENSE).

Dependencies keep their own licenses (some are GPL), and they should be checked before further usage of the application.
