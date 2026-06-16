"""AudioAction runtime: load a model file and map audio -> 13-DoF commands @ 10 fps.

A model file (e.g. audioaction_a.bin) is a self-contained, GPU-compiled artifact. This module loads it and
exposes the audio->commands call; it holds no model definition itself.
"""
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audio_frontend as af

DOF = 13
FPS = 10


class Model:
    def __init__(self, model_path, device="cuda"):
        self.device = device
        self._tmp = None
        so, kernel_dir = self._resolve(Path(model_path))
        self.fn = self._load(str(so), device, kernel_dir)
        self.fps = FPS

    def _resolve(self, model_path):
        """Model files are bundles; unpack to a private temp dir and return (lib_path, kernel_dir).
        Resolving kernels from kernel_dir makes a model file portable to any machine/path."""
        if zipfile.is_zipfile(model_path):
            import tempfile
            self._tmp = tempfile.TemporaryDirectory(prefix="audioaction_")
            with zipfile.ZipFile(model_path) as z:
                z.extractall(self._tmp.name)
            inner = next(Path(self._tmp.name).glob("*.so"))
            return inner, self._tmp.name
        return model_path, str(model_path.parent)

    @staticmethod
    def _load(lib_path, device, kernel_dir):
        from torch.utils import _pytree as pytree
        if device == "cpu":
            runner = torch._C._aoti.AOTIModelContainerRunnerCpu(lib_path, 1)
        else:
            runner = torch._C._aoti.AOTIModelContainerRunnerCuda(lib_path, 1, device, kernel_dir)
        out_spec = pytree.treespec_loads(runner.get_call_spec()[1])

        def fn(*args, **kwargs):
            flat = [x for x in pytree.tree_flatten((args, kwargs))[0] if isinstance(x, torch.Tensor)]
            return pytree.tree_unflatten(runner.run(flat), out_spec)
        return fn

    def warmup(self, n=2):
        z = torch.zeros(1, af.N_MELS, af.CHUNK_FRAMES, device=self.device)
        with torch.no_grad():
            for _ in range(n):
                self.fn(z)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()

    @torch.no_grad()
    def infer(self, audio: np.ndarray) -> np.ndarray:
        """float32 mono @16 kHz waveform -> (T, 13) commands in [0,1] @10 fps."""
        chunks, nvalid, T = af.wav_to_chunks(audio, self.device)
        parts, total, K = [], 0, len(chunks)
        for i, (seg, nv) in enumerate(zip(chunks, nvalid)):
            out = self.fn(seg.to(self.device).float())[0].detach().cpu().numpy()   # (300,13)
            ncmd = max(1, nv // 5)
            take = ncmd if i < K - 1 else max(1, min(out.shape[0], T - total))
            parts.append(out[:take]); total += take
        cmd = np.concatenate(parts, 0)
        if len(cmd) < T:
            cmd = np.concatenate([cmd, np.repeat(cmd[-1:], T - len(cmd), 0)], 0)
        return cmd[:T].astype(np.float32)

    @torch.no_grad()
    def infer_timed(self, audio: np.ndarray):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.time()
        cmd = self.infer(audio)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.time() - t0
        dur = len(cmd) / FPS
        timing = {"compute_ms": round(dt * 1000, 2), "audio_s": round(dur, 3),
                  "n_frames": int(len(cmd)), "fps": FPS,
                  "rtf": round(dt / max(dur, 1e-6), 5),
                  "speedup_x": round(max(dur, 1e-6) / max(dt, 1e-9), 1)}
        return cmd, timing

    def infer_wav(self, path) -> np.ndarray:
        return self.infer(af.load_wav(path))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--model", default=str(HERE / "audioaction_a.bin"))
    args = ap.parse_args()
    m = Model(args.model); m.warmup()
    cmd, t = m.infer_timed(af.load_wav(args.wav))
    print(f"{Path(args.wav).name}: {cmd.shape}  compute={t['compute_ms']}ms  "
          f"audio={t['audio_s']}s  speedup={t['speedup_x']}x")
