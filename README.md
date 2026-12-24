# VoiceManager

A local server for streaming speech-to-text (STT) and text-to-speech (TTS) over one WebSocket. A client sends 16 kHz mono PCM and gets interim and final transcripts back. On the same socket it sends text and gets PCM audio back. STT and TTS run at the same time (full duplex).

The WebSocket protocol is the contract. Clients can be written in any language. This repo ships one Python client, `voicemanager.client`, and full client integration docs in [docs/client-integration.md](docs/client-integration.md). [docs/architecture.md](docs/architecture.md) shows the processes and the data flow in diagrams.

## Built for conversation

VoiceManager is made for voice agents that talk with a person in real time. One socket carries both directions at once, so the agent can listen while it speaks.

- **Streaming, not only batch.** For STT, the client sends audio as it is captured. It gets interim transcripts (`is_final=false`) while the person speaks, and a final transcript (`is_final=true`) when they stop. To transcribe a recording, `transcribe_file` in the Python client streams the file and returns all the transcripts at once. For TTS there are two modes. `tts` is batch: it takes the full text and returns its audio. `tts_stream` takes text fragments as an LLM produces them, so the audio starts before the reply is complete. Forward every token as it arrives. The server finds the sentence boundaries and groups the text itself.
- **End of speech.** The audiocpp STT engine uses Silero VAD to detect when the person stops speaking, also when the client streams the microphone without a pause.
- **Barge-in.** `tts_cancel` stops a reply at once. The server sends one `audio_end` with `reason: "cancelled"` and no more audio for that request, so the agent can stop talking when the person starts.
- **Turns.** `turn_start` opens a new turn, and each transcript carries the `turn_id` of the audio it came from. A client can then drop late transcripts that belong to a turn it already ended.
- **Turn engine.** With `VM_TURN_ENGINE=tyger`, a client can opt in to a turn-taking model that hears the mic and the reply as it plays. The server then sends `turn_end` when the user's turn ended, `turn_empty` when a turn ended and the STT gave no words, and `barge` when the user cut in over the reply, which it stops itself (`audio_end` reason `interrupted`). See [Tyger](#tyger).
- **Wake word.** With `VM_WAKE_ENGINE=sherpa`, a client with no keyword spotter of its own can opt in to a wake word that the server detects. The connection stays dormant until the server hears one of its phrases, then the server sends `wake` and listens. A phrase is plain text and needs no training. See [Server-side wake word](#server-side-wake-word).
- **Flush.** A `tts_stream` frame with `flush: true` speaks the buffered text now and keeps the request open for more text.
- **Clause mode.** A client that streams a few words at a time can set `chunking: "clause"` on the first `tts_stream` frame. The server then holds the text and cuts pieces by clause marks, word counts and how much audio is still unplayed, so the speech is smoother. The default is `"sentence"`. `flush` and `done` keep their meaning. Six settings tune it: `VM_TTS_CLAUSE_FIRST_WORDS` (3), `VM_TTS_CLAUSE_FIRST_DEADLINE_MS` (300), `VM_TTS_CLAUSE_LATER_WORDS` (12), `VM_TTS_CLAUSE_MARGIN_MS` (1000), `VM_TTS_CLAUSE_MARK_MIN_WORDS` (3) and `VM_TTS_CLAUSE_WORD_GRACE_MS` (250). See [Clause mode](docs/client-integration.md#2-clause-mode-chunking-clause).

These features are optional. A client that does not use them gets plain STT and TTS. [Turn-taking protocol surface](docs/client-integration.md#turn-taking-protocol-surface) in `docs/client-integration.md` gives the frames and the rules a client must follow.

## Conversation with a text LLM

VoiceManager does STT and TTS. The language model and the decision of when to speak belong to the client. There are two ways to build that client, and the conversation features above serve both.

**The classic pattern, with any LLM.** The client streams the microphone and waits for the person to finish: the final transcript, or the end of speech that Silero VAD detects on the audiocpp STT engine. It sends the turn to any text LLM and forwards the reply tokens to `tts_stream` as they arrive, with `chunking: "clause"` so the speech is smooth, or on the VoXtream engine where one request is one continuous generation. When a new transcript arrives while the reply plays, the client sends `tts_cancel` and the person has interrupted. This works with a stock chat model and gives a complete voice agent. What it cannot do is overlap: the agent only starts after the person stops.

**The micro-turn pattern, experimental.** A text LLM can act full duplex if the client gives it a turn every 600 ms. Each turn carries the words heard in that window (or a no-voice tag), and the model answers with a few words to speak next, or a single `listen` token. The model reads the person between every few words it says, so it can start a reply before the person has finished, keep going on "mm-hm" and stop on "wait". The idea is from the DuplexCascade paper (https://arxiv.org/abs/2603.09180) and the Codacus video "Can a Local LLM Speak and Listen at the Same Time?" (https://www.youtube.com/watch?v=shJLycXjhVY). A prompt alone does not make a chat model do this; it needs an adapter. The published one is a small LoRA for Qwen3.6-35B-A3B (https://huggingface.co/codacus/Qwen3.6-35B-A3B-MicroTurn-Duplex-LoRA, base GGUF https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF), served by llama.cpp's llama-server with `--lora`. The client also needs the probability of the `listen` token from the server, because the published rule is to listen when it is 30% or more and otherwise pick a word.

This is work in progress and the results so far are mixed. On our rig a turn takes about 120 ms, well inside the 600 ms budget, and the first audio arrives 0.7 to 1.6 s after the person's last word. Clause mode and then the VoXtream engine were built to fix the choppy speech that 2-3 words per turn produced; with VoXtream the delivery has no seams and the first audio comes about 220 ms after the model's first words. What is not solved is the turn-taking itself: in live calls the adapter often stays on `listen` after a spoken question. The STT also splits words across the 600 ms ticks, which may be part of it. The published adapter works only with Qwen3.6-35B-A3B. The goal is an adapter for a larger main model, such as Qwen3.8-Flash-Next, one of the coming Qwen4 releases or GLM-5.3-Flash, trained with the same kind of synthetic turn data, and the engine changes it needs (token probabilities, prefix-cache reuse on a history that only grows). None of that exists yet.

Nothing in the server depends on the adapter. Clause mode, flush, cancel, turn ids and the VoXtream engine are plain protocol features that any client can use with any LLM.

**Reference client.** `scripts/voice_agent.py` runs both patterns over VoiceManager with the microphone and speaker (headphones, there is no echo cancellation), with `VOICEMANAGER_TOKEN` set in the shell. `classic` talks to any OpenAI-compatible chat endpoint (`--url`, default the local llama-swap, and `--model`): it dispatches on the server's endpoint frame, supersedes the reply if the final revises the text, streams the reply token by token through clause mode, and cancels it when the person talks over it. `microturn` runs the micro-turn loop and needs the LoRA model above under llama-server or llama-swap; `replay` runs that loop on a scripted call as text. Both live modes write a JSON lines log and a WAV of what played under `runs/`. The script is built on the Python client's `duplex()` session, which runs STT and TTS at the same time on one connection; `docs/client-integration.md` documents it beside the frames and the rules for any other language.

## Engines

You select one STT engine and one TTS engine at startup with `.env`.

| Kind | `.env` value | Engine | Notes |
|---|---|---|---|
| STT | `VM_STT_ENGINE=audiocpp` | Nemotron-3.5 ASR streaming (or Voxtral Realtime) in an audio.cpp sidecar | Default. Lowest latency. Needs the sidecar build below. |
| STT | `VM_STT_ENGINE=whisper` | faster-whisper + silero-vad | Works on CPU. |
| STT | `VM_STT_ENGINE=nemotron` | NVIDIA NeMo, Nemotron streaming | Needs `requirements-nemotron.txt`. |
| STT | `VM_STT_ENGINE=qwen` | Qwen3-ASR through vLLM | Needs `requirements-qwen.txt`. |
| TTS | `VM_TTS_ENGINE=audiocpp` | Breeze-TTS 2, Qwen3-TTS, dots.tts or VoxCPM2 in an audio.cpp sidecar | Default (Breeze-TTS 2). Preset voices from `voices/designed/refs.json`. |
| TTS | `VM_TTS_ENGINE=openvoice` | OpenVoice v2 + MeloTTS | The only engine with voice cloning (`/voice/upload`). |
| TTS | `VM_TTS_ENGINE=vibevoice` | VibeVoice-Realtime-0.5B | Preset voices. |
| TTS | `VM_TTS_ENGINE=voxtream` | VoXtream2.1 in its own Python sidecar | Reads streamed text at the speaking rate: one generation per `tts_stream` request, no seams. Preset voices from `voices/designed/refs.json`. English. |

### Why there are so many engines

VoiceManager started with Whisper for STT and OpenVoice for TTS. The first goal was the interface: one WebSocket protocol that hides the engine from the client. With that protocol stable, engines became cheap to add, so we tried new models as they came out. Each engine was a step toward low-latency, real-time streaming in both directions:

- Whisper and OpenVoice transcribe and speak in whole segments. They are simple and run on a CPU, but the client waits for each segment.
- Qwen3-ASR added interim transcripts while the user speaks. VibeVoice added streaming TTS.
- Parakeet, and later Nemotron through NeMo, added cache-aware streaming STT.
- audio.cpp runs GGUF models for both STT and TTS in a native sidecar process, one per session. It gave the lowest latency we measured: on a warm session the first TTS audio arrives in about 110-170 ms with Breeze-TTS 2 and 50-85 ms with Qwen3-TTS. The first request after a sidecar starts is slower, because the sidecar loads the model then. It needs no Python model stack, and a crash in the engine stops only that session's sidecar. New models often arrive there quickly, which is how Breeze-TTS 2, Qwen3-TTS, dots.tts, VoxCPM2 and Voxtral Realtime were added. It is now the default for both STT and TTS.

We kept the older engines. The automated tests still cover each one, and each has a use: Whisper and OpenVoice run without a GPU or a C++ build, OpenVoice is the only engine that clones a voice from an upload, and the others are a starting point for anyone who wants to compare models behind the same protocol.

## Requirements

- Linux (tested on Ubuntu) and Python 3.12+
- An NVIDIA GPU with CUDA is strongly recommended. CPU works for Whisper and OpenVoice, but slowly.
- For the audio.cpp engine: CMake, Ninja, a C++ compiler and the CUDA toolkit

## Native Windows / Windows 原生支持

This fork adds a Windows x64 transport/build path for the audio.cpp sidecar. It is not a bundled VoiceManager installer: you must build a compatible audio.cpp revision and the sidecar, install VoiceManager's Python requirements, and provide your own model files. See the bilingual [Windows build guide](docs/windows-build.md) for prerequisites, commands, tests, and limitations.

本 fork 增加了 audio.cpp sidecar 的 Windows x64 transport/编译路径，但不是打包好的 VoiceManager 安装程序：仍需编译兼容版本的 audio.cpp 与 sidecar、安装 VoiceManager Python requirements，并自行准备模型文件。依赖、命令、测试和限制见双语 [Windows 编译指南](docs/windows-build.md)。


```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .        # installs the voicemanager command
cp .env.example .env
```

### What gets installed

`requirements.txt` installs the server, the Python client and the default audiocpp STT and TTS engines. Each other engine has its own file. Install it only if you use that engine:

| File | Engine | Notes |
|---|---|---|
| `requirements.txt` | audiocpp (default) | Includes PyTorch, which Silero VAD needs. |
| `requirements-whisper.txt` | `whisper` | faster-whisper. |
| `requirements-openvoice.txt` | `openvoice` | MeloTTS from GitHub. OpenVoice itself comes from a clone (see below). |
| `requirements-vibevoice.txt` | `vibevoice` | VibeVoice from GitHub and diffusers. |
| `requirements-nemotron.txt` | `nemotron` | NeMo from a pinned git commit. Large. |
| `requirements-qwen.txt` | `qwen` | qwen-asr and vLLM. Large. |
| `requirements-wake.txt` | wake word (`VM_WAKE_ENGINE=sherpa`) | sherpa-onnx and sentencepiece. Small, CPU only. |

`python setup_models.py` checks the engines you configure or name. If their packages are missing, it asks before it installs the file.

The audiocpp engines run their models in the sidecar. They use PyTorch only for Silero VAD, which runs on the CPU. To skip the CUDA build of PyTorch (several GB), install the CPU wheels first. Skip this if you also run Whisper, OpenVoice, VibeVoice or NeMo on the GPU, because those need the CUDA build.

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Then set up the engines you want. Each subsection below is independent.

### audio.cpp engine (STT and TTS)

The audio.cpp engine runs each session in its own sidecar process (`sidecar/`), which links a prebuilt audio.cpp engine. VoiceManager is tested against audio.cpp commit `04a37f2e80ff2dbcdd84cc67848a970bd02a73e0`. Use that commit.

1. Get audio.cpp at the pinned commit:

   ```bash
   git clone https://github.com/0xShug0/audio.cpp 3rdParty/audio.cpp
   git -C 3rdParty/audio.cpp checkout 04a37f2e80ff2dbcdd84cc67848a970bd02a73e0
   ```

2. Build the audio.cpp engine with CUDA and the model families the sidecar serves:

   ```bash
   cmake -S 3rdParty/audio.cpp -B 3rdParty/audio.cpp/build/linux-cuda-release -G Ninja \
       -DCMAKE_BUILD_TYPE=RelWithDebInfo -DGGML_CUDA=ON \
       -DAUDIOCPP_MODEL_SET=custom \
       -DAUDIOCPP_MODELS="nemotron_asr;voxtral_realtime;dots_tts;voxcpm2;breeze_tts;qwen3_tts"
   cmake --build 3rdParty/audio.cpp/build/linux-cuda-release
   ```

3. Build the sidecar:

   ```bash
   cmake -S sidecar -B sidecar/build -G Ninja
   cmake --build sidecar/build
   ```

   The binary is `sidecar/build/bin/audiocpp_sidecar`, which is the default for `VM_AUDIOCPP_SIDECAR_BIN`. `sidecar/README.md` tells how to build against an audio.cpp tree in a different location.

4. Download the GGUF models:

   ```bash
   python setup_models.py
   ```

   With no arguments, `setup_models.py` sets up only the engines that are configured. With the defaults, it downloads the Nemotron-3.5 ASR f16 and Breeze-TTS 2 q8_0 GGUFs from the Hugging Face repo `audio-cpp/audio.cpp-gguf` into `models/audiocpp/`. That is where `VM_AUDIOCPP_MODEL` and `VM_AUDIOCPP_TTS_MODEL` point by default. Read each model's license before you use it. Breeze-TTS 2 has a non-commercial license.

5. The defaults need no `.env` change. They are:

   ```
   VM_STT_ENGINE=audiocpp
   VM_AUDIOCPP_MODEL=models/audiocpp/Nemotron-3.5-ASR-Streaming-0.6B-GGUF/nemotron-3.5-asr-streaming-0.6b-f16.gguf
   VM_AUDIOCPP_MODEL_TASK=nemotron-3.5-asr-streaming

   VM_TTS_ENGINE=audiocpp
   VM_AUDIOCPP_TTS_MODEL=models/audiocpp/Breeze-TTS-2-GGUF/breeze-tts-2-q8_0.gguf
   VM_AUDIOCPP_TTS_MODEL_TASK=breeze-tts-streaming
   VM_AUDIOCPP_TTS_REQUEST_OPTIONS=seed=2

   VM_AUDIOCPP_DEVICE=0
   ```

   Relative paths resolve against the clone (see Configuration), so the server finds them from any directory. To use a different GGUF, set its path in `.env` and run `python setup_models.py` again. The other TTS tasks are `qwen3-tts-streaming`, `dots-tts-streaming` and `voxcpm2-tts-streaming`. The other STT task is `voxtral-mini-4b-realtime-asr-streaming`. `.env.example` lists the GGUF that each task needs, and the VRAM and concurrency settings.

Each WebSocket session starts its own sidecar on `VM_AUDIOCPP_DEVICE`, so each session costs GPU memory. `VM_AUDIOCPP_MAX_SIDECARS` (default 4) limits the number of concurrent sessions. The server refuses a session over the limit with close code 4002.

The TTS voices are the presets in `voices/designed/refs.json`. Each entry pairs a reference WAV with its exact transcript. The default voice is `designed_female_s101` (`VM_AUDIOCPP_TTS_VOICE`). To add a voice, add a WAV and an entry to that file.

Copyright notice: the `lcars_demo` voice is made from computer voice clips from Star Trek: The Next Generation. That audio is copyrighted by its owners and is included for personal, non-commercial use only. VoiceManager is not affiliated with or endorsed by the owners of Star Trek. The `designed_*` voices are synthetic and were made with voice design.

### Whisper and OpenVoice

```bash
pip install -r requirements-whisper.txt
python setup_models.py whisper     # the faster-whisper model in VM_WHISPER_MODEL

pip install -r requirements-openvoice.txt
git clone https://github.com/myshell-ai/OpenVoice.git ../OpenVoice
pip install -e ../OpenVoice
python setup_models.py openvoice   # OpenVoice v2 checkpoints and NLTK data
```

### VibeVoice

```bash
pip install -r requirements-vibevoice.txt
python setup_models.py vibevoice
```

Set `VM_TTS_ENGINE=vibevoice`. The voice is `VM_VIBEVOICE_VOICE` (for example Carter, Davis, Emma, Frank, Grace or Mike).

### VoXtream

VoXtream (https://github.com/herimor/voxtream) is a streaming TTS model that takes text word by word and speaks it in one continuous generation. The other engines synthesize each sentence or clause piece on its own, so a reply that arrives a few words at a time restarts its delivery at every piece. VoXtream reads the text at the speaking rate, so a `tts_stream` request is one generation from its first word to its last and `flush` has nothing to do. It pins an older PyTorch than VoiceManager, so it runs as a separate process from its own virtual environment, which VoiceManager starts and stops with the server.

```bash
python3.12 -m venv venv-voxtream
venv-voxtream/bin/pip install "voxtream>=0.2" fastapi uvicorn   # the sidecar serves with fastapi and uvicorn
sudo apt install espeak-ng     # the phonemizer runs the espeak-ng program
```

Set `VM_TTS_ENGINE=voxtream`. The first start downloads the weights (about 2.5 GB) into the Hugging Face cache. Settings, all optional:

- `VM_VOXTREAM_PY`: the python of that environment (default `venv-voxtream/bin/python`, relative to the VoiceManager home).
- `VM_VOXTREAM_PORT`: the loopback port the sidecar listens on (default 8256).
- `VM_VOXTREAM_VOICES`, `VM_VOXTREAM_VOICE`: the preset voices file (default `voices/designed/refs.json`, the reference WAV of each entry is the voice) and the default voice (`designed_female_s101`). A request's `voice` picks another preset.
- `VM_VOXTREAM_READY_TIMEOUT`: seconds to wait for the sidecar to load (default 180).
- `VM_VOXTREAM_COMPILE`: `torch.compile` the model for a lower first-packet latency at the cost of minutes of startup (default off).

The first request on each preset encodes its reference clip and saves the result beside the WAV as `<name>.prompt.npy` (gitignored); later requests reuse it, which took about 50 ms off the first-word latency on the rig. VoXtream only checks that the file exists, so delete the `.prompt.npy` after replacing a preset WAV.

The server watches the sidecar and starts it again when it dies (a crash, an OOM kill). While the sidecar is gone or loading again, `GET /health` answers 503 with `status: "degraded"` and `tts: null`, and a TTS request ends at once with `audio_end` reason `error`; it is 200 `ok` again once the sidecar is ready. A restart that fails is logged and tried again every few seconds. STT is not affected.

The GPU is the one `VM_DEVICE` resolves to. The model needs about 2.2 GB of VRAM. One generation is capped at 60 s of audio by the shipped generator config: a `tts_stream` request whose speech would run past 60 s is cut there with a normal `audio_end` (reason `complete`) and the rest of its text is dropped, so keep one request to one reply. Voice cloning from an upload (`/voice/upload`) is not offered on this engine (the upload answers 400); it is English only; and the weights are published under CC BY-NC 4.0, so check the licence before any commercial use.

### Tyger

Tyger (https://huggingface.co/nineninesix/tyger) is a turn-taking model by NineNineSix. It hears the user's mic and the agent's reply as it plays at the client, and decides when the user's turn ended and when the user cut in over the reply. With it on, a client that opts in gets `turn_end` and `barge` frames, and the server ends a barged reply itself and keeps the reply's echo out of the STT. A client that does not opt in sees no change. The frames are in [Turn engine](docs/client-integration.md#turn-engine), and `scripts/voice_agent.py classic --turn-engine tyger` is a client that uses them. It works only with the audiocpp STT engine (`VM_STT_ENGINE=audiocpp`); on another STT engine every opt-in is refused with `turn_engine_unsupported`.

Tyger pins its own PyTorch and transformers 5.x, so it runs as one separate process from its own virtual environment, which VoiceManager starts and stops with the server. All sessions share that one process.

```bash
python3.12 -m venv venv-tyger
# torch needs a CUDA build for your driver: with uv, --torch-backend=auto picks it
uv pip install --python venv-tyger/bin/python -r requirements-tyger.txt --torch-backend=auto
# or with pip, the PyTorch index for your CUDA version (cuXXX, for example cu130)
venv-tyger/bin/pip install -r requirements-tyger.txt --index-url https://download.pytorch.org/whl/cuXXX --extra-index-url https://pypi.org/simple

python setup_models.py tyger   # run with the server's python
```

`python setup_models.py tyger` downloads the model bundle (`VM_TYGER_MODEL`, default `nineninesix/tyger`) at the pinned revision `VM_TYGER_REVISION` into the Hugging Face cache, where the sidecar loads it from, and checks each file against the checksums in the bundle's `config.json`. If the download is refused, the bundle may need a Hugging Face login: set `HF_TOKEN` or run `hf auth login`, then run it again. `VM_TYGER_MODEL` can also be the path of a local bundle directory, which is checked without a download.

Set `VM_TURN_ENGINE=tyger`. The other settings are optional:

- `VM_TYGER_PY`: the python of that environment (default `venv-tyger/bin/python`, relative to the VoiceManager home).
- `VM_TYGER_DEVICE`: the GPU for the model. Blank (the default) means the device `VM_DEVICE` resolves to; else `auto`, `cpu`, `cuda` or `cuda:N`.
- `VM_TYGER_PORT`: the loopback port the sidecar listens on (default 8257).
- `VM_TYGER_READY_TIMEOUT`: seconds to wait for the sidecar to load the model (default 180).
- The turn rules, on Tyger's 80 ms frames: `VM_TYGER_ENDPOINT_THRESHOLD` (0.915) and `VM_TYGER_ENDPOINT_DEBOUNCE` (2 frames) end a turn, after at least `VM_TYGER_MIN_SPEECH_MS` (350) of voice; `VM_TYGER_BARGE_THRESHOLD` (0.6) and `VM_TYGER_BARGE_DEBOUNCE` (2 frames) make a barge, never in the first `VM_TYGER_WARMUP_FRAMES` (6) after a reply starts to play; audio below the voice gate is silence, and `VM_TYGER_SILENCE_FALLBACK_MS` (1200) of it ends a turn that the model has not ended.
- The voice gate is calibrated per connection. Each session measures the room from its first 2 s of mic audio heard while no reply plays, and sets its gate to the room level plus `VM_TYGER_GATE_MARGIN_DB` (8 dB), no lower than `VM_TYGER_VOICE_GATE_DB` (-50 dBFS, also the gate before calibration) and no higher than `VM_TYGER_GATE_MAX_DB` (-38 dBFS). So the silence fallback works on a mic whose room sits above -50 dBFS. To pin a fixed gate, set the margin to 0 and the max to the gate.
- The mic hold: `VM_TYGER_HOLD_TAIL_MS` (150) of room echo after a reply stops stays out of the STT, and with no playback start from the client `VM_TYGER_START_WAIT_MS` (2000) after a reply's `audio_end` the held mic audio goes to the STT as if the reply never played. After a playback stop, the held audio waits until the sidecar has scored the mic audio up to the stop plus the tail, or up to the end of the last hop sent in speaking mode over the reply if that is later, so a barge at the very end of a reply still counts; the same `VM_TYGER_START_WAIT_MS` of mic audio bounds that wait.
- The barge lead-in: at a barge the STT decoder first gets `VM_TYGER_BARGE_LEAD_MS` (600) ms of low white noise (about -61 dBFS), then the mic audio from the barge onset. Without a lead-in the streaming decoder gave no text for some short answers spoken over a reply ("yes", "do it again"), and then no `turn_end` came for them. 0 turns it off. There is no new frame and no new field, and the client gets no part of the noise. A client can see two things in its transcription frames: a barge is an utterance boundary for the STT, so speech from before the reply that the decoder had not flushed gets its own final, on its own `segment_index`, before the frames of the barge audio. And a barge whose audio continues what the STT already has (the user talks through the start of a reply) gets no flush and no lead-in, so that speech stays one utterance.

`.env.example` lists all of them with an explanation.

The model needs about 3 GiB of GPU memory. The server does not start if the sidecar does not come up; the error names the setting to fix. While the server runs, it watches the sidecar and starts it again when it dies. Each opted-in session then gets one `turn_engine_lost` error frame and goes on without the turn engine; a new connection can opt in again once the sidecar is back.

Short answers over a reply. When all users of the server speak one language, set the STT language: `VM_AUDIOCPP_REQUEST_OPTIONS=language=en-US`. The Nemotron model detects the language by default (`language=auto`), and on auto-detect it gives no text, or text in another language, for some short answers. Other languages use their own code (`da-DK`, for example). The effect was measured on a small sample: 8 captured barges of one live session (one speaker, one browser microphone), each an answer of one to three words spoken over a reply, replayed from the barge onset through the STT sidecar. With 200 ms of digital silence in front of the audio (close to the behaviour before the lead-in), 7 of 8 got the correct text with `language=en-US` and 5 of 8 with auto-detect. With the 600 ms noise lead-in, 8 of 8 did with `language=en-US` and 7 of 8 with auto-detect. To measure on your own setup, set the debug setting `VM_TYGER_BARGE_CAPTURE_DIR` to a directory, which then gets a capture of each barge, and replay that directory with `venv/bin/python scripts/barge_capture_replay.py CAPTURE_DIR --request-options "language=en-US"`. The script sends each capture through the STT sidecar with and without the lead-in and prints the final text. The captures hold the user's voice, so remove them after the diagnosis.

Experimental: barge-in on speakers. On speakers Tyger may not hear a barge in the middle of a long reply, because the reply's echo is in the mic with the user. `VM_TYGER_PREFILTER=voxlock` puts a target-speaker filter (VoxLock, https://huggingface.co/arbazsiddiqui/voxlock) in the sidecar: each connection first calibrates its voice gate, then learns the user's voice from its first 3 s of speech above that gate while no reply plays (until then no barge fires), and from then on, while a reply plays, Tyger hears only that voice, with noise at `VM_TYGER_PREFILTER_FLOOR_DB` (default -52 dBFS) and no reply channel. It needs `onnxruntime-gpu` with its CUDA libraries in `venv-tyger` (it is in `requirements-tyger.txt`) and its models: run `python setup_models.py tyger` again with the setting on. It runs on the sidecar's GPU only, never on the CPU, and adds about 0.5 GiB. A client needs no change. The server sends it a `barge_state` frame while it learns the voice (`learning`) and when barge-in works (`ready`), so that it can tell the user. See [Barge-in on speakers](docs/client-integration.md#barge-in-on-speakers-the-experimental-pre-filter).

Licences. The bundle is under the OpenMDW License Agreement, version 1.1 (OpenMDW-1.1), and has two parts. The Tyger turn-taker (the `turn_taker.*` tensors) and Tyger's configuration and documentation are NineNineSix's, under OpenMDW-1.1. The ASR encoder is NVIDIA's Nemotron 3.5 ASR Streaming 0.6B (the `nemotron.*` tensors and the files in `nemotron/`), unchanged, under NVIDIA's own licence grant for it, also OpenMDW-1.1 (https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b). `setup_models.py` fetches only the files the sidecar loads, so read `LICENSE.md`, `NOTICE.md` and `licenses/OpenMDW-1.1.txt` on the model page before you use or share the weights. The turn rules in `src/voicemanager/pipeline/tyger/` (`rules.py` and parts of `scorer.py`) are adapted from tyger-s2s (https://github.com/nineninesix-ai/tyger-s2s), which is under the Apache License 2.0 (Apache-2.0); its `LICENSE` and a `NOTICE` that names the source files and the changes are next to that code.

### Server-side wake word

A client that has no keyword spotter of its own can let the server listen for a wake phrase. The client streams its mic all the time and sends a `wake_word` frame. The connection is then dormant: its audio goes only to a keyword spotter, not to the STT. When the spotter hears a phrase, the server sends a `wake` frame and starts to listen. A `listen_stop` frame makes the connection dormant again. A client that does not send `wake_word` sees no change. The frames are in [Server-side wake word](docs/client-integration.md#server-side-wake-word).

A wake phrase is plain text, for example `hey computer` or `hey hermes`. No model is trained for it, so each deployment and each connection can have its own phrases. The engine is the sherpa-onnx keyword spotter (https://github.com/k2-fsa/sherpa-onnx) with its English model of 3.3 million parameters. It runs on the CPU in the server process and needs no GPU. It is off by default. To turn it on:

```bash
pip install -r requirements-wake.txt
# in .env: VM_WAKE_ENGINE=sherpa and VM_WAKE_MODEL_DIR=models/kws
python setup_models.py wake
```

`python setup_models.py wake` downloads the model (about 17 MB) into `VM_WAKE_MODEL_DIR` and checks it against a pinned SHA-256. `VM_WAKE_PHRASES` (default `hey computer`) is the list a connection gets when it names no phrases. The server does not start if the model or the packages are missing; the error names what to fix. To try a phrase or a threshold on a recording with no server running, use `scripts/wake_probe.py`.

A phrase of two words is heard more reliably than one word. The numbers in the guide come from synthesized speech with no room noise, so expect lower recall and some false wakes in a real room.

Licences. sherpa-onnx is under the Apache License 2.0. The model comes from the sherpa-onnx project's model releases and was trained on the GigaSpeech corpus. VoiceManager does not ship it; check the terms of the model and of GigaSpeech for your use.

## Configuration

All settings are `VM_*` variables in `.env`. `.env.example` lists each one with its default and an explanation. The server does not start if `.env` contains an unknown `VM_` key.

`.env` lives in the VoiceManager home directory, and relative paths in settings (models, the sidecar binary, voice files) resolve against it. The server and the `voicemanager` command therefore behave the same from any directory. The home is `$VOICEMANAGER_HOME` when set, else the clone (for a `pip install -e .` install), else `~/.config/voicemanager/`.

Some important settings:

- `VM_HOST`, `VM_PORT`: the listen address (default `0.0.0.0:8255`). 8255 spells TALK on a phone keypad.
- `VM_LOG_LEVEL`: `DEBUG`, `INFO`, `WARNING` or `ERROR` (default `INFO`), for the `voicemanager` loggers and the Tyger sidecar's log.
- `VM_DEVICE`: `auto` (the CUDA GPU with the most free memory), `cpu`, `cuda` or `cuda:N`. The audio.cpp engine uses `VM_AUDIOCPP_DEVICE` instead.
- `VM_DB_PATH`: the user store (default `~/.local/state/voicemanager/state.db`)
- `VM_SESSION_TIMEOUT`: close an inactive session after this many seconds (default 300)

### Server-side barge-in

The server can detect when the user cuts in over a reply and stop the reply itself. To turn it on:

1. Use the audiocpp STT engine: `VM_STT_ENGINE=audiocpp` (the default).
2. Install the Tyger environment and its model as in [Tyger](#tyger).
3. Set `VM_TURN_ENGINE=tyger` in `.env`.
4. For speakers instead of headphones, also set `VM_TYGER_PREFILTER=voxlock` and run `python setup_models.py tyger` again to fetch the VoxLock models. This is experimental and needs a CUDA GPU.
5. Restart the server.

Each client must opt in with a `turn_engine` frame before its first audio and report when each reply starts and stops playing. See [Turn engine](docs/client-integration.md#turn-engine). `scripts/voice_agent.py classic --turn-engine tyger` is a client that does this.

What to expect on speakers. At the start of each connection the server measures the room for 2 s and sets the voice gate from it. Then it learns the user's voice from 3 s of speech heard while no reply plays. Barge-in works only after that, so the user cannot cut into the first reply of a session that opens with the agent speaking. It has been tested with an Anker PowerConf A3301 USB speakerphone, and with a USB mic beside desktop speakers. On headphones the pre-filter is not needed. To look into a bad session, record it with `scripts/voice_agent.py classic --turn-engine tyger --capture`, then replay the capture offline with `venv-tyger/bin/python scripts/tyger_prefilter_check.py runs/classic/<stamp>` (it needs the GPU and the VoxLock models). The replay prints the calibrated gate, when the voice was learned, and each barge.

## Users and tokens

Clients authenticate with a bearer token in the `Authorization: Bearer <token>` header. Each token belongs to a user. The server keeps users and tokens in a SQLite file (`VM_DB_PATH`) and stores only the SHA-256 of each token.

Make a user and a token on the server host:

```bash
voicemanager user add myuser                       # asks for a password
# Now you can sign in to the web UI (see Web UI below) to make tokens there,
# or continue with the commands below.
voicemanager user token add myuser my-client       # prints the vmp_... token one time
voicemanager user token voice myuser my-client designed_male_s202   # optional
```

A token can have its own voice. The server selects the voice in this order: the `voice` field of the request, then the voice of the token, then the `.env` default.

Other commands: `voicemanager user list|passwd|remove` and `voicemanager user token list|revoke`. Add `--help` to any command for its options.

### Web UI

Open `http://<host>:<port>/` and sign in. A user can make and revoke their own tokens, set the voice of a token and change their password. A user that was added with `--no-password` cannot sign in, but can own tokens. The web UI uses no JavaScript. After 5 failed sign-ins in 15 minutes, the server locks the sign-in for that user.

## Run

```bash
source venv/bin/activate
voicemanager serve
```

`python -m voicemanager` does the same thing. The server loads the models at startup and does not start if a model does not load. `GET /health` does not need a token.

### Run as a service

`contrib/systemd/` has two sample units. Each file starts with its install steps and the lines to adjust.

- `contrib/systemd/system/voicemanager.service` is a system unit that runs the server as one user. Replace `you` with that account.
- `contrib/systemd/user/voicemanager.service` is a user unit for `systemctl --user`.

The server and its audio.cpp sidecars write their logs to stderr, so systemd puts them in the journal: `journalctl -u voicemanager -f` for the system unit, and `journalctl --user -u voicemanager -f` for the user unit.

## Use

Connect to `ws://<host>:<port>/ws/stream` with the header `Authorization: Bearer <token>`. The server starts with a `ready` message that gives the session id, the active engines, `available_voices` and `default_voice`. Binary frames go to STT. JSON text frames (`tts`, `tts_stream`, `tts_cancel`) go to TTS.

The Python client wraps the protocol:

```python
from voicemanager.client import VoiceManagerClient

async with VoiceManagerClient(token="vmp_...") as client:
    results = await client.transcribe_file("audio.wav")           # STT

    pcm, rate = await client.synthesize_tts("Hello world")        # TTS
    client.save_tts_to_file(pcm, "output.wav", rate)

    pcm, rate = await client.synthesize_tts("Hello", voice="designed_male_s202")
```

**[docs/client-integration.md](docs/client-integration.md)** is the full reference: message schemas, close codes, REST endpoints (`/health`, `/info`, `/voice/upload`), the client methods and known problems. Use it to write a client in a different language.

## Tests

```bash
pip install -r requirements-dev.txt
./venv/bin/python -m pytest tests/
```

The automated tests do not need a server, a GPU, models or audio hardware. Some `tests/test_*.py` files are manual scripts for a running server. `tests/conftest.py` excludes them from the pytest run.

## License

The VoiceManager code is under the MIT License. See `LICENSE`.

Other parts have their own terms:

- Model weights have their own licenses. Breeze-TTS 2 has a non-commercial license. Read each model's license before you use it.
- The `lcars_demo` voice is for personal, non-commercial use only. See the copyright notice above.
- The openvoice extra (`requirements-openvoice.txt`) installs GPL packages: Unidecode and phonemizer.
- The Tyger turn-engine bundle is under OpenMDW-1.1, NVIDIA's Nemotron weights in it under NVIDIA's own OpenMDW-1.1 grant, and the turn-rule code adapted from tyger-s2s in `src/voicemanager/pipeline/tyger/` is under Apache-2.0 with its `LICENSE` and `NOTICE` there. See [Tyger](#tyger). The experimental pre-filter's VoxLock code in `src/voicemanager/pipeline/tyger/voxlock/` is adapted from voxlock 1.3.0 and its models are fetched from Hugging Face; both are under Apache-2.0, with the `LICENSE` and `NOTICE` there.
