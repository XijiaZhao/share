# AudioAction — deployment

AudioAction maps speech audio to robot lip-servo commands, in real time:

```
INPUT   16 kHz mono audio   ────────►   OUTPUT   13-DoF servo commands, streaming @ 10 fps
```

## Contents

```
audioaction_a.bin / audioaction_b.bin   the model files (GPU artifacts; pick one in config.yml)
config.yml                  host, port, and which model to serve
meta.json                   input/output contract
serve.py                    runs the model on a port
runtime.py / audio_frontend.py   loader + audio pre-processing
mel_filters.npz             audio pre-processing data
requirements.txt
Dockerfile
testapp/                    optional browser tester (pick/upload a wav, see commands + latency)
```

## Requirements

An NVIDIA GPU with CUDA. The model files are built for **RTX 4090 (compute capability 8.9)**; a
different GPU generation needs a rebuilt model file. Python 3.10 + the packages in `requirements.txt`
(or just use Docker).

## Run

**Docker (recommended):**
```bash
docker build -t audioaction:1.0 .
docker run --gpus all -p 8025:8025 audioaction:1.0
```
(needs the NVIDIA Container Toolkit on the host for `--gpus`.)

**Or install and run directly:**
```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install numpy soundfile pyyaml
python serve.py --config config.yml          # -> http://0.0.0.0:8025
```

## Choosing the model

There are two model files. Select which one to serve in `config.yml`:

```yaml
model: a            # or: b
models:
  a: audioaction_a.bin
  b: audioaction_b.bin
```

or override at launch: `python serve.py --model b`. Check the active model with `GET /healthz`.

## API

| method | path | body | returns |
|---|---|---|---|
| GET  | `/healthz` | — | `{status, model, fps:10, dof:13, device}` |
| GET  | `/meta` | — | input/output contract |
| POST | `/infer` | audio bytes (wav/flac/… or raw PCM, see below) | `{n_frames, fps, dof, commands:[[13]…], timing}` |
| POST | `/infer?format=npy` | audio | `(T,13)` float32 `.npy` download (timing in `X-Timing` header) |
| POST | `/infer?format=csv` | audio | `time_s` + 13 columns CSV |
| POST | `/stream` | audio | NDJSON stream, one `{i,t,cmd[13]}` per frame; `?paced=1` emits at 10 fps |

Raw PCM input (for a hardware audio pipeline) is accepted via header
`X-Audio-Format: pcm_f32_16k` (float32) or `pcm_s16_16k` (int16), 16 kHz mono.

```bash
curl -s -X POST --data-binary @clip.wav http://localhost:8025/infer | jq '.timing, .n_frames'
curl -s -X POST --data-binary @clip.wav "http://localhost:8025/infer?format=npy" -o commands.npy
curl -s -N -X POST --data-binary @clip.wav "http://localhost:8025/stream?paced=1"
```

**Output:** `commands[t]` is the 13-DoF servo vector for 10 fps frame `t` (covering audio seconds
`t/10 … (t+1)/10`), each value in `[0,1]`. Stream the rows straight to the servos at 10 fps. Typical
compute time is a few milliseconds per clip — far faster than real time.

## Test app

A small browser tool to try the model — see `testapp/README.md`.
