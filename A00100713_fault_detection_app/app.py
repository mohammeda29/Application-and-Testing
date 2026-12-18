from __future__ import annotations
import os
from flask import Flask, jsonify, request
from inference import FaultDetector, InputError
MAX_UPLOAD_MB = 20
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_MB * 1024 * 1024
detector = FaultDetector(num_threads=int(os.environ.get('TORCH_THREADS', '1')))
FORM = '<!doctype html><title>Machine fault detection from sound</title>\n<h2>Machine fault detection from sound (ConvAE, per machine ID)</h2>\n<form method=post action=/predict enctype=multipart/form-data>\n<p>Machine ID: <select name=machine_id>{opts}</select></p>\n<p>WAV (mono, 16-bit, 16 kHz): <input type=file name=file accept=.wav></p>\n<p><input type=submit value=Score></p></form>\n<p>Educational prototype. Thresholds were calibrated on DCASE 2020 Task 2 normal clips only.</p>'

@app.get('/')
def index():
    opts = ''.join((f'<option>{m}</option>' for m in detector.machine_ids))
    return FORM.format(opts=opts)

@app.get('/health')
def health():
    return jsonify(status='ok', machine_ids=detector.machine_ids, channels=list(detector.channels))

@app.post('/predict')
def predict():
    try:
        if request.is_json:
            body = request.get_json(silent=True)
            if not isinstance(body, dict):
                raise InputError('JSON body must be an object.', 400)
            if 'logmel_patches' not in body:
                raise InputError("JSON body needs 'logmel_patches'.", 400)
            out = detector.predict(body.get('machine_id'), patches=body['logmel_patches'])
        else:
            f = request.files.get('file')
            if f is None:
                raise InputError("No file uploaded. Send multipart field 'file'.", 400)
            out = detector.predict(request.form.get('machine_id'), wav_bytes=f.read(), filename=f.filename or '')
        return (jsonify(out), 200)
    except InputError as exc:
        return (jsonify(error=str(exc)), exc.status)

@app.errorhandler(413)
def too_large(_):
    return (jsonify(error=f'File larger than {MAX_UPLOAD_MB} MB.'), 413)
if __name__ == '__main__':
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', '5000')))
