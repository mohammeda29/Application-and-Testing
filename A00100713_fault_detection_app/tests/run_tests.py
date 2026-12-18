import io
import json
import platform
import statistics
import sys
import time
import wave
from pathlib import Path
import numpy as np
import torch
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / 'tests'))
torch.set_num_threads(1)
import app as flask_app
import notebook_reference as nb
client = flask_app.app.test_client()
LOGS = APP / 'logs'
LOGS.mkdir(exist_ok=True)
REAL = APP / 'tests' / 'clips' / 'real'
SYN = APP / 'tests' / 'clips' / 'synthetic'

def clips(folder):
    out = []
    for p in sorted(folder.glob('*.wav')) if folder.exists() else []:
        parts = p.stem.split('__')
        if len(parts) >= 2 and parts[0] in nb.CFG['thresholds']:
            out.append({'path': p, 'machine_id': parts[0], 'label': parts[1]})
    return out

def post_wav(path_or_bytes, machine_id, name=None):
    data = path_or_bytes.read_bytes() if isinstance(path_or_bytes, Path) else path_or_bytes
    name = name or (path_or_bytes.name if isinstance(path_or_bytes, Path) else 'clip.wav')
    form = {'machine_id': machine_id, 'file': (io.BytesIO(data), name)}
    return client.post('/predict', data=form, content_type='multipart/form-data')
real, syn = (clips(REAL), clips(SYN))
source = 'real DCASE clips' if real else 'synthetic clips (DCASE audio not available)'
pool = real if real else syn
summary = [f'Environment: Python {platform.python_version()}, torch {torch.__version__}, {platform.machine()}, torch threads = {torch.get_num_threads()}', f'Clip source: {source} ({len(pool)} clips)', '']
nets = {m: nb.load_net(m) for m in nb.CFG['checkpoints']}
par = []
for c in [c for c in pool if c['label'] == 'normal'] or pool:
    ref = nb.notebook_score(c['machine_id'], c['path'], nets[c['machine_id']])
    r_wav = post_wav(c['path'], c['machine_id']).get_json()
    patches = nb.clip_patches(c['path']).tolist()
    r_json = client.post('/predict', json={'machine_id': c['machine_id'], 'logmel_patches': patches}).get_json()
    par.append({'clip': c['path'].name, 'machine_id': c['machine_id'], 'notebook_score': ref, 'flask_wav_score': r_wav['score'], 'flask_patch_score': r_json['score'], 'abs_diff_wav': abs(ref - r_wav['score']), 'abs_diff_patch': abs(ref - r_json['score'])})
max_diff = max((max(p['abs_diff_wav'], p['abs_diff_patch']) for p in par))
parity_pass = max_diff < 1e-05
json.dump({'source': source, 'tolerance': 1e-05, 'n': len(par), 'max_abs_diff': max_diff, 'pass': parity_pass, 'rows': par}, open(LOGS / 'parity.json', 'w'), indent=2)
summary += [f"[1] PARITY  n={len(par)}  max |notebook - flask| = {max_diff:.3e}  (tolerance 1e-5) -> {('PASS' if parity_pass else 'FAIL')}", '']
uns = []
for kind in ('fan', 'pump'):
    cand = [c for c in pool if c['machine_id'].startswith(kind)]
    pick = []
    for lab in ('normal', 'anomaly', 'normal', 'anomaly'):
        for c in cand:
            if c['label'] == lab and c not in pick and (c['machine_id'] not in [p['machine_id'] for p in pick]):
                pick.append(c)
                break
    for c in pick[:3]:
        r = post_wav(c['path'], c['machine_id']).get_json()
        uns.append({'clip': c['path'].name, 'machine_id': c['machine_id'], 'label': c['label'], 'score': r['score'], 'threshold': r['threshold'], 'decision': r['decision'], 'correct': r['decision'] == c['label'], 'cpu_latency_ms': r['cpu_latency_ms']})
json.dump({'source': source, 'rows': uns}, open(LOGS / 'unseen.json', 'w'), indent=2)
summary.append(f'[2] UNSEEN INPUTS ({source})')
summary.append(f"    {'clip':42s} {'label':8s} {'score':>9s} {'thresh':>8s} decision  ok")
for u in uns:
    summary.append(f"    {u['clip']:42s} {u['label']:8s} {u['score']:9.4f} {u['threshold']:8.4f} {u['decision']:8s}  {('Y' if u['correct'] else 'N')}")
summary.append(f"    correct: {sum((u['correct'] for u in uns))}/{len(uns)}")
summary.append('')

def wav_bytes(sr=16000, n=16000, ch=1, sw=2):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(sw)
        wf.setframerate(sr)
        wf.writeframes(np.zeros(n * ch, dtype=f'<i{sw}').tobytes())
    return buf.getvalue()
good = pool[0]['path']
cases = [('non-wav extension (.txt)', lambda: post_wav(b'hello world', 'fan_id_00', 'notes.txt')), ('non-wav bytes named .wav', lambda: post_wav(b'\x89PNG\r\n\x1a\n' + b'0' * 64, 'fan_id_00', 'fake.wav')), ('mp3-style bytes named .wav', lambda: post_wav(b'ID3\x03\x00' + b'0' * 64, 'fan_id_00', 'x.wav')), ('wrong sample rate 44.1 kHz', lambda: post_wav(wav_bytes(sr=44100, n=44100), 'fan_id_00', 'sr44k.wav')), ('wrong sample rate 8 kHz', lambda: post_wav(wav_bytes(sr=8000, n=8000), 'pump_id_00', 'sr8k.wav')), ('stereo wav', lambda: post_wav(wav_bytes(ch=2), 'fan_id_00', 'stereo.wav')), ('zero-byte upload', lambda: post_wav(b'', 'fan_id_00', 'empty.wav')), ('valid header, zero samples', lambda: post_wav(wav_bytes(n=0), 'fan_id_00', 'zero.wav')), ('truncated header', lambda: post_wav(wav_bytes()[:30], 'fan_id_00', 'trunc.wav')), ("unknown machine_id 'valve_id_00'", lambda: post_wav(good, 'valve_id_00')), ("unknown machine_id 'fan_id_01'", lambda: post_wav(good, 'fan_id_01')), ('missing machine_id', lambda: client.post('/predict', data={'file': (io.BytesIO(good.read_bytes()), 'a.wav')}, content_type='multipart/form-data')), ('missing file field', lambda: client.post('/predict', data={'machine_id': 'fan_id_00'}, content_type='multipart/form-data')), ('patch JSON wrong shape', lambda: client.post('/predict', json={'machine_id': 'fan_id_00', 'logmel_patches': [[1.0, 2.0]]})), ('patch JSON with NaN', lambda: client.post('/predict', data='{"machine_id":"fan_id_00","logmel_patches":' + json.dumps([[[0.0] * 64] * 63 + [[float('nan')] * 64]]).replace('NaN', 'NaN') + '}', content_type='application/json'))]
inv = []
for name, fn in cases:
    r = fn()
    body = r.get_json(silent=True) or {}
    inv.append({'case': name, 'status': r.status_code, 'error': body.get('error'), 'rejected': r.status_code >= 400 and 'score' not in body})
json.dump({'rows': inv}, open(LOGS / 'invalid.json', 'w'), indent=2)
summary.append('[3] INVALID INPUTS')
for i in inv:
    summary.append(f"    {i['case']:34s} HTTP {i['status']}  {('REJECTED' if i['rejected'] else 'ACCEPTED!')}  {i['error']}")
summary.append(f"    rejected: {sum((i['rejected'] for i in inv))}/{len(inv)}")
summary.append('')
N = 100
lat_c = pool[0]
data = lat_c['path'].read_bytes()
for _ in range(5):
    post_wav(data, lat_c['machine_id'], 'warm.wav')
e2e, model_only = ([], [])
for _ in range(N):
    t0 = time.perf_counter()
    r = post_wav(data, lat_c['machine_id'], 'lat.wav')
    e2e.append((time.perf_counter() - t0) * 1000)
    model_only.append(r.get_json()['cpu_latency_ms'])
patches = nb.clip_patches(lat_c['path'])
ae_only = []
for _ in range(N):
    t0 = time.perf_counter()
    flask_app.detector.score_patches(lat_c['machine_id'], patches)
    ae_only.append((time.perf_counter() - t0) * 1000)

def st(v):
    return {'mean_ms': statistics.fmean(v), 'p50_ms': float(np.percentile(v, 50)), 'p95_ms': float(np.percentile(v, 95)), 'min_ms': min(v), 'max_ms': max(v)}
lat = {'calls': N, 'torch_threads': torch.get_num_threads(), 'clip': lat_c['path'].name, 'cpu': platform.processor() or platform.machine(), 'end_to_end_flask_request': st(e2e), 'server_side_predict': st(model_only), 'autoencoder_forward_only': st(ae_only)}
json.dump(lat, open(LOGS / 'latency.json', 'w'), indent=2)
summary.append(f'[4] CPU LATENCY  ({N} calls, 1 torch thread, 10 s clip)')
for k in ('end_to_end_flask_request', 'server_side_predict', 'autoencoder_forward_only'):
    s = lat[k]
    summary.append(f"    {k:28s} mean {s['mean_ms']:7.2f} ms | p50 {s['p50_ms']:7.2f} | p95 {s['p95_ms']:7.2f}")
(LOGS / 'summary.txt').write_text('\n'.join(summary) + '\n')
print('\n'.join(summary))
