import json
import wave
from pathlib import Path
import librosa
import numpy as np
import torch
import torch.nn.functional as F
ART = Path(__file__).resolve().parents[1] / 'artefacts'
CFG = json.loads((ART / 'config.json').read_text())
SR, N_FFT, HOP = (16000, 1024, 512)
N_MELS, POWER, FLOOR = (64, 2.0, 1e-10)
PATCH_T, PATCH_STRIDE = (64, 64)
CPU_CHANNELS = (8, 16, 32)
stats = CFG['normalisation']
device = torch.device('cpu')

def read_wav16(path):
    with wave.open(str(path), 'rb') as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(f'Expected mono 16-bit WAV: {path}')
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sr != SR:
        raise ValueError(f'Expected {SR} Hz, got {sr} Hz: {path}')
    return np.frombuffer(raw, dtype='<i2').astype(np.float32)

def clip_patches(path):
    n_needed = 4 * PATCH_T
    floor_log = float(np.log10(FLOOR))
    y = read_wav16(path).astype(np.float32) / 32768.0
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=POWER)
    logmel = np.log10(np.maximum(mel, FLOOR)).astype(np.float32)
    if logmel.shape[1] < n_needed:
        logmel = np.pad(logmel, ((0, 0), (0, n_needed - logmel.shape[1])), constant_values=floor_log)
    return logmel[:, :n_needed].reshape(N_MELS, 4, PATCH_T).transpose(1, 0, 2)

def scaled(mid, patches):
    st = stats[mid]
    return (patches.astype(np.float32) - st['mean']) / st['std']

class ConvAE(torch.nn.Module):

    def __init__(self, channels=CPU_CHANNELS):
        super().__init__()
        c1, c2, c3 = channels
        self.enc = torch.nn.Sequential(torch.nn.Conv2d(1, c1, 3, 2, 1), torch.nn.ReLU(), torch.nn.Conv2d(c1, c2, 3, 2, 1), torch.nn.ReLU(), torch.nn.Conv2d(c2, c3, 3, 2, 1), torch.nn.ReLU())
        self.dec = torch.nn.Sequential(torch.nn.ConvTranspose2d(c3, c2, 4, 2, 1), torch.nn.ReLU(), torch.nn.ConvTranspose2d(c2, c1, 4, 2, 1), torch.nn.ReLU(), torch.nn.ConvTranspose2d(c1, 1, 4, 2, 1))

    def forward(self, x):
        return self.dec(self.enc(x))

def ae_clip_score(net, patches):
    net.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(patches, dtype=np.float32)).to(device)
        rec = net(x)
        return float(F.mse_loss(rec, x, reduction='mean').item())

def load_net(mid):
    ck = torch.load(ART / CFG['checkpoints'][mid], map_location='cpu', weights_only=True)
    net = ConvAE(tuple(ck['channels']))
    net.load_state_dict(ck['state_dict'])
    return net

def notebook_score(mid, wav_path, net=None):
    net = net or load_net(mid)
    p = scaled(mid, clip_patches(wav_path)).reshape(-1, 1, PATCH_T, PATCH_T)
    return ae_clip_score(net, p)
