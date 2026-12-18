from __future__ import annotations
import io
import json
import time
import wave
from pathlib import Path
import librosa
import numpy as np
import torch
import torch.nn.functional as F
ART_DIR = Path(__file__).resolve().parent / 'artefacts'

class InputError(ValueError):

    def __init__(self, message: str, status: int=400):
        super().__init__(message)
        self.status = status

class ConvAE(torch.nn.Module):

    def __init__(self, channels=(8, 16, 32)):
        super().__init__()
        c1, c2, c3 = channels
        self.enc = torch.nn.Sequential(torch.nn.Conv2d(1, c1, 3, 2, 1), torch.nn.ReLU(), torch.nn.Conv2d(c1, c2, 3, 2, 1), torch.nn.ReLU(), torch.nn.Conv2d(c2, c3, 3, 2, 1), torch.nn.ReLU())
        self.dec = torch.nn.Sequential(torch.nn.ConvTranspose2d(c3, c2, 4, 2, 1), torch.nn.ReLU(), torch.nn.ConvTranspose2d(c2, c1, 4, 2, 1), torch.nn.ReLU(), torch.nn.ConvTranspose2d(c1, 1, 4, 2, 1))

    def forward(self, x):
        return self.dec(self.enc(x))

class FaultDetector:

    def __init__(self, art_dir: Path=ART_DIR, num_threads: int=1):
        torch.set_num_threads(num_threads)
        self.cfg = json.loads((Path(art_dir) / 'config.json').read_text(encoding='utf-8'))
        mel = self.cfg['mel']
        self.sr = int(mel['sample_rate'])
        self.n_fft = int(mel['n_fft'])
        self.hop = int(mel['hop_length'])
        self.n_mels = int(mel['n_mels'])
        self.power = float(mel['power'])
        self.floor = float(mel['log_floor'])
        self.patch_t = int(self.cfg['patch']['width'])
        self.n_patches = int(self.cfg['patch']['patches_per_clip'])
        self.channels = tuple(self.cfg['channels'])
        self.thresholds = {k: float(v) for k, v in self.cfg['thresholds'].items()}
        self.norm = self.cfg['normalisation']
        self.models = {}
        for mid, fname in self.cfg['checkpoints'].items():
            ck = torch.load(Path(art_dir) / fname, map_location='cpu', weights_only=True)
            if tuple(ck['channels']) != self.channels:
                raise RuntimeError(f"{fname}: channels {ck['channels']} != config {self.channels}")
            net = ConvAE(self.channels)
            net.load_state_dict(ck['state_dict'])
            net.eval()
            self.models[mid] = net
        self.machine_ids = sorted(self.models)

    def check_machine_id(self, machine_id):
        if not machine_id or not isinstance(machine_id, str):
            raise InputError("machine_id is required, e.g. 'fan_id_00'.", 400)
        if machine_id not in self.models:
            raise InputError(f"Unknown machine_id '{machine_id}'. Valid: {self.machine_ids}", 422)
        return machine_id

    def decode_wav(self, data: bytes, filename: str | None=None) -> np.ndarray:
        if filename is not None and (not filename.lower().endswith('.wav')):
            raise InputError('Only .wav files are accepted.', 415)
        if not data:
            raise InputError('Uploaded file is empty (zero bytes).', 400)
        if len(data) < 12 or data[:4] != b'RIFF' or data[8:12] != b'WAVE':
            raise InputError('File is not a RIFF/WAVE file.', 415)
        try:
            with wave.open(io.BytesIO(data), 'rb') as wf:
                ch, sw, sr, n = (wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes())
                raw = wf.readframes(n)
        except (wave.Error, EOFError) as exc:
            raise InputError(f'Unreadable or truncated WAV header ({type(exc).__name__}: {exc}).', 415)
        if ch != 1 or sw != 2:
            raise InputError(f'Expected mono 16-bit PCM, got {ch} channel(s), {8 * sw}-bit.', 422)
        if sr != self.sr:
            raise InputError(f'Expected sample rate {self.sr} Hz, got {sr} Hz.', 422)
        if n == 0 or len(raw) == 0:
            raise InputError('WAV contains zero audio samples.', 422)
        if n < self.n_fft:
            raise InputError(f'Clip too short: {n} samples (< n_fft = {self.n_fft}).', 422)
        return np.frombuffer(raw, dtype='<i2').astype(np.float32)

    def logmel_patches(self, wav_int16_float: np.ndarray) -> np.ndarray:
        y = wav_int16_float.astype(np.float32) / 32768.0
        mel = librosa.feature.melspectrogram(y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop, n_mels=self.n_mels, power=self.power)
        logmel = np.log10(np.maximum(mel, self.floor)).astype(np.float32)
        need = self.n_patches * self.patch_t
        if logmel.shape[1] < need:
            logmel = np.pad(logmel, ((0, 0), (0, need - logmel.shape[1])), constant_values=float(np.log10(self.floor)))
        return logmel[:, :need].reshape(self.n_mels, self.n_patches, self.patch_t).transpose(1, 0, 2)

    def check_patches(self, arr) -> np.ndarray:
        try:
            x = np.asarray(arr, dtype=np.float32)
        except (TypeError, ValueError):
            raise InputError('logmel_patches must be a numeric array.', 422)
        if x.ndim == 2:
            x = x[None]
        if x.ndim != 3 or x.shape[1:] != (self.n_mels, self.patch_t) or x.shape[0] < 1:
            raise InputError(f'logmel_patches must have shape (n, {self.n_mels}, {self.patch_t}); got {tuple(x.shape)}.', 422)
        if not np.isfinite(x).all():
            raise InputError('logmel_patches contains NaN or Inf.', 422)
        return x

    def score_patches(self, machine_id: str, patches: np.ndarray) -> float:
        st = self.norm[machine_id]
        x = ((patches.astype(np.float32) - st['mean']) / st['std']).reshape(-1, 1, self.patch_t, self.patch_t)
        with torch.no_grad():
            xt = torch.from_numpy(np.ascontiguousarray(x))
            return float(F.mse_loss(self.models[machine_id](xt), xt, reduction='mean').item())

    def predict(self, machine_id: str, wav_bytes: bytes | None=None, filename: str | None=None, patches=None) -> dict:
        t0 = time.perf_counter()
        mid = self.check_machine_id(machine_id)
        if patches is not None:
            p = self.check_patches(patches)
            source = 'logmel_patches'
        else:
            p = self.logmel_patches(self.decode_wav(wav_bytes, filename))
            source = 'wav'
        score = self.score_patches(mid, p)
        thr = self.thresholds[mid]
        ms = (time.perf_counter() - t0) * 1000.0
        return {'machine_id': mid, 'input': source, 'n_patches': int(p.shape[0]), 'score': score, 'threshold': thr, 'decision': 'anomaly' if score >= thr else 'normal', 'cpu_latency_ms': round(ms, 3)}
