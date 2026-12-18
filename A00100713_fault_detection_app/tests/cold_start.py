import io, json, sys, time
from pathlib import Path
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
t0 = time.perf_counter()
import app as flask_app
load_ms = (time.perf_counter() - t0) * 1000
c = flask_app.app.test_client()
clip = sorted((APP / 'tests/clips/real').glob('*.wav')) or sorted((APP / 'tests/clips/synthetic').glob('*normal*.wav'))
clip = clip[0]
mid = clip.name.split('__')[0]
t1 = time.perf_counter()
c.post('/predict', data={'machine_id': mid, 'file': (io.BytesIO(clip.read_bytes()), clip.name)})
first_ms = (time.perf_counter() - t1) * 1000
out = {'import_and_load_8_models_ms': round(load_ms, 1), 'first_request_ms': round(first_ms, 1), 'clip': clip.name}
json.dump(out, open(APP / 'logs/cold_start.json', 'w'), indent=2)
print(out)
