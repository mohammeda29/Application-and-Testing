import hashlib
import sys
import wave
from pathlib import Path
import numpy as np
SR, DUR, SEED = (16000, 10.0, 42)
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / 'clips' / 'synthetic'

def proxy_wave(wav, key):
    seed = SEED + int(hashlib.md5(str(key).encode('utf-8')).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    out = wav.astype(np.float32).copy()
    start = int(rng.integers(0, int(0.6 * len(out))))
    length = min(8000, len(out) - start)
    out[start:start + length] += 2.5 * float(np.abs(out).mean() + 1e-05) * rng.standard_normal(length)
    return np.clip(out * 0.65, -1, 1)

def machine_clip(kind, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * DUR)) / SR
    f0 = rng.uniform(45, 60) if kind == 'fan' else rng.uniform(25, 35)
    hum = sum((0.6 / k * np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 2 * np.pi)) for k in range(1, 9)))
    noise = rng.standard_normal(len(t))
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(len(t), 1 / SR)
    shape = 1.0 / np.sqrt(1 + (freqs / (1500 if kind == 'fan' else 600)) ** 2)
    noise = np.fft.irfft(spec * shape, n=len(t))
    y = 0.5 * hum / np.abs(hum).max() + 0.5 * noise / np.abs(noise).max()
    return (0.05 * y / np.abs(y).max()).astype(np.float32)

def write(path, y):
    pcm = np.clip(np.round(y * 32767), -32768, 32767).astype('<i2')
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    mids = [f'{k}_id_{s}' for k in ('fan', 'pump') for s in ('00', '02', '04', '06')]
    for i, mid in enumerate(mids):
        kind = mid.split('_')[0]
        for j in range(3):
            y = machine_clip(kind, 1000 + 10 * i + j)
            write(OUT / f'{mid}__normal__syn{j}.wav', y)
            write(OUT / f'{mid}__anomaly__syn{j}.wav', proxy_wave(y, f'{mid}_{j}'))
    print('wrote', len(list(OUT.glob('*.wav'))), 'clips to', OUT)
