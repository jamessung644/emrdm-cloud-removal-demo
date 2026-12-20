"""Local web demo: EMRDM cloud removal on your own computer.

    .venv/bin/python demo/app.py            # then open http://127.0.0.1:7861
    .venv/bin/python demo/app.py --open     # also open the browser
Only the Python standard library is used for the server (no new packages in .venv).

/api/stream runs the selected models on the same input with the same seed (same noise), one sampler update at a
time and alternating between models, and sends every intermediate state to the page as soon as it exists
(one JSON object per line). A 'work' event goes out right before each piece of work starts (waiting for another
run, loading a model, computing a step), so the page's "AI is running" display follows the real state.
"""
import argparse, base64, io, json, sys, threading, time, traceback, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from engine import (CHOICES, GROUPS, METHODS, PAPER_STEPS, ROOT, SEED_STEP, Engine, kind_of, png, psnr4, restore_steps,
                    to_uint8)
from combine import clean_photos
from extra_models import kinds, load_input, restore_three_steps

DEMO = ROOT / 'demo'
CUHK_TEST = ROOT / 'data' / 'CUHK-CR1' / 'test'
CUHK_SCENES = [('25', 'Unseen test image')]
engine = Engine()


def data_url(arr):
    return 'data:image/png;base64,' + base64.b64encode(png(arr)).decode()


def jpg_url(arr, q=88):
    buf = io.BytesIO(); Image.fromarray(np.ascontiguousarray(arr)).save(buf, format='JPEG', quality=q)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def split(img4):
    """HxWx4 uint8 -> (RGB data URL, NIR data URL)."""
    return data_url(np.ascontiguousarray(img4[..., :3])), data_url(np.ascontiguousarray(img4[..., 3]))


def split_jpg(img4):
    return jpg_url(img4[..., :3]), jpg_url(img4[..., 3])


NAMES = {'chuncheon': ('Chuncheon', 'Gangwon, Korea'), 'taipei': ('Taipei', 'Taiwan'),
         'yunlin_farmland': ('Yunlin farmland', 'Taiwan'), 'zhongli_taoyuan': ('Zhongli', 'Taoyuan · near NCU')}


def examples():
    out = []
    for f in sorted((DEMO / 'internet_images').glob('*/source.json')):
        s = json.loads(f.read_text())
        name, region = NAMES.get(f.parent.name, (s['place'], ''))
        out.append({'id': 's2:' + f.parent.name, 'title': name, 'region': region, 'tag': 'Sentinel-2 · 10 m/pixel · from the internet',
                    'subtitle': f"Cloudy {s['cloudy']['date']} · clear {s['clear']['date']} ({s['days_apart']} days apart)",
                    'kind': 'sentinel2', 'source': s, 'extra': kinds(f.parent.name)})
    for sid, note in CUHK_SCENES:
        if (CUHK_TEST / 'rgb_cloud' / f'{sid}.png').exists():
            out.append({'id': 'cuhk:' + sid, 'title': f'CUHK-CR1 #{sid}', 'region': note,
                        'tag': 'CUHK-CR1 · ~0.5 m/pixel · same kind as the training data · typical score among test images',
                        'subtitle': 'Has a clear ground truth from the same time, so PSNR is computed', 'kind': 'cuhk'})
    return out


EXAMPLES = examples()
THUMBS = {}


def load_example(eid, normalize):
    kind, key = eid.split(':', 1)
    if kind == 's2':
        cloudy, ref = engine.from_sentinel2(DEMO / 'internet_images' / key, normalize)
        return cloudy, ref, None
    from image_io import read_pair
    c = read_pair(CUHK_TEST / 'rgb_cloud' / f'{key}.png', CUHK_TEST / 'nir_cloud' / f'{key}.png')
    r = to_uint8(read_pair(CUHK_TEST / 'rgb_label' / f'{key}.png', CUHK_TEST / 'nir_label' / f'{key}.png'))
    return c, r, int(key)


def thumbs():
    for e in EXAMPLES:
        if e['id'].startswith('s2:'):   # natural-colour quick-look (the model input itself looks grey after matching)
            THUMBS[e['id']] = data_url(np.asarray(Image.open(DEMO / 'internet_images' / e['id'][3:] / 'cloudy_preview.png').convert('RGB')))
            continue
        c, _, _ = load_example(e['id'], True)
        THUMBS[e['id']] = data_url(np.ascontiguousarray(to_uint8(c)[..., :3]))


def prepare(req):
    """Input tensor, reference (or None), scene number (CUHK only), sampling seed, notes for the page."""
    seed, normalize = int(req.get('seed', 3407)), bool(req.get('normalize', True))
    notes, scene, ref, ref_label = [], None, None, None
    src = req['source']
    if src['type'] == 'example':
        cloudy, ref, scene = load_example(src['id'], normalize)
        if src['id'].startswith('s2:'):
            ref_label = 'Clear reference (different date)'
            notes.append('The clear image was taken on a different date, so land, water and crops may have changed. '
                         'PSNR is not computed; compare by eye.')
            notes.append('Sentinel-2 is 10 m/pixel, about 20× coarser than the CUHK-CR1 training images (~0.5 m/pixel). '
                         'The model has never seen images like this.')
        else:
            ref_label = 'Clear ground truth (same time)'
            notes.append('CUHK-CR1 test images have a clear ground truth taken at the same time, so 4-band PSNR is computed. '
                         'The seed rule matches the server evaluation (seed × 1000 + image number).')
    else:
        rgb = base64.b64decode(src['rgb'].split(',', 1)[-1])
        nir = base64.b64decode(src['nir'].split(',', 1)[-1]) if src.get('nir') else None
        cloudy, approx = engine.from_upload(rgb, nir, normalize)
        notes.append('The uploaded image was center-cropped to a square and resized to 256×256.')
        if approx:
            notes.append('No near-infrared (NIR) image was given, so the mean RGB brightness is used instead (approximation). '
                         'The model was never trained on input like this, so the result is not reliable.')
    eff_seed = seed * 1000 + scene if scene is not None else seed
    return cloudy, ref, ref_label, scene, eff_seed, notes


def run(req):
    """Single model, whole result at once (kept for scripts; the page uses /api/stream)."""
    cloudy, ref, _, scene, eff_seed, notes = prepare(req)
    model, method = req.get('model', 'ours_s3407'), req.get('method', 'mean4')
    if kind_of(model) != 'photo':
        raise ValueError('This model runs only on the page (/api/stream).')
    r = engine.run(cloudy, model, method=method, seed=eff_seed)
    inp, out = r['input'], r['output']
    res = {'images': {}, 'info': {'device': engine.device, 'model': model, 'method': method, 'sampling_seed': eff_seed,
                                  'seconds_per_sample': [round(s, 2) for s in r['seconds']], 'seconds_total': round(sum(r['seconds']), 2)},
           'notes': notes}
    res['images']['input_rgb'], res['images']['input_nir'] = split(inp)
    res['images']['output_rgb'], res['images']['output_nir'] = split(out)
    if ref is not None:
        res['images']['ref_rgb'], res['images']['ref_nir'] = split(ref)
    if scene is not None:
        res['info']['psnr_input_vs_ref'] = round(psnr4(inp, ref), 3)
        res['info']['psnr_output_vs_ref'] = round(psnr4(out, ref), 3)
    return res


def color_input(req, cloudy):
    """The same photo without near-infrared: the mean of R, G and B takes its place before the brightness is matched."""
    src, normalize = req['source'], bool(req.get('normalize', True))
    if src['type'] != 'example':
        return engine.from_upload(base64.b64decode(src['rgb'].split(',', 1)[-1]), None, normalize)[0]
    if src['id'].startswith('s2:'):
        return engine.from_sentinel2(DEMO / 'internet_images' / src['id'][3:], normalize, nir=False)[0]
    x = cloudy.clone(); x[:, 3] = x[:, :3].mean(1)
    return x


class Job:
    """One model's input, number of steps and display for this run."""

    def __init__(self, model, req, cloudy, ref, ref_label, steps):
        label, self.kind, self.uses, _ = CHOICES[model]
        self.model, self.place, self.clean_steps = model, req['source'].get('id', '').partition(':')[2], steps
        self.steps = PAPER_STEPS[self.kind] if steps == 4 else steps   # '4' on the page means the paper setting
        self.info = {'id': model, 'label': label, 'kind': self.kind, 'steps': self.steps}
        self.view = to_uint8
        if self.kind == 'photo':
            self.tensors = (cloudy,)
            return
        if self.kind == 'color':
            self.tensors = (color_input(req, cloudy),)
            self.info.update(input=self.urls(to_uint8(self.tensors[0]), split), ref_label=ref_label)
            if ref is not None:
                self.info['ref'] = self.urls(ref, split)
            return
        if req['source']['type'] != 'example' or self.kind not in kinds(self.place):
            raise ValueError(f'{label} has no prepared input for this image.')
        d = load_input('three' if self.kind == 'mix' else self.kind, self.place)
        self.tensors, self.view = d['tensors'], d['view']
        self.info.update(input=self.urls(d['input'], split), ref=self.urls(d['ref'], split), ref_label=d['ref_label'],
                         figs=[{'src': jpg_url(a, 92), 'cap': cap} for a, cap in d['figs']])

    def clean(self, seed):
        """EMRDM + 3 photos, first part: work events while the one-photo model cleans the three photos."""
        steps = clean_photos(engine.models[self.uses[0]], self.place, seed, self.clean_steps)
        while True:
            try:
                yield next(steps)
            except StopIteration as e:
                self.tensors = (torch.from_numpy(e.value)[None],)
                return

    def generator(self, seed):
        net = engine.models[self.uses[-1]]
        if self.kind in ('three', 'mix'):
            return restore_three_steps(net, self.tensors[0], seed=seed, num_steps=self.steps)
        cond = self.tensors[1] if self.kind == 'radar' else None
        return restore_steps(net, self.tensors[0], seed=seed, num_steps=self.steps, cond=cond)

    def urls(self, img, how=split_jpg):
        """The 3-photo model gives no near-infrared band and 'color only' has no real one, so their 'nir' picture is null."""
        no_nir = self.kind in ('three', 'mix', 'color')
        rgb, nir = how(img[..., [0, 1, 2, 0]] if no_nir else img)
        return {'rgb': rgb, 'nir': None if no_nir else nir}


SCORE = 'Score under thick cloud (PSNR, mean of 4 runs), official and ours: '
NOTES = {
    'color': 'EMRDM, color only: the near-infrared band is replaced by the brightness of the photo. This is not the setting of the paper. '
             'Both models were trained with near-infrared, so this shows what they do without it. ' + SCORE
             + 'Taipei 22.4 and 22.7 dB; Yunlin 22.9 and 23.1 dB; Zhongli 22.0 and 22.2 dB.',
    'mix': 'EMRDM + 3 photos (my combination, no new training): the one-photo model first cleans the cloudy parts of three photos, then '
           'the EMRDM authors’ 3-photo model joins them. Both sides use the same 3-photo model. ' + SCORE
           + 'Taipei 25.9 and 25.6 dB; Yunlin 26.1 and 25.9 dB; Zhongli 26.6 and 26.4 dB. '
           'The 3-photo model alone scored higher: Taipei 27.0 dB, Yunlin 26.4 dB, Zhongli 27.0 dB.',
    'photo': 'EMRDM + NIR: one photo with color and near-infrared, the setting of the paper. Thick cloud also hides the ground from '
             'near-infrared, so one photo is not enough there. ' + SCORE + 'Taipei 22.3 and 22.4 dB; Yunlin 22.4 and 22.6 dB; '
             'Zhongli 21.6 and 21.1 dB. That is not higher than with color only. Near-infrared helps under thin cloud: on 38 CUHK-CR1 '
             'test photos it added 3.4 dB to the official model and 3.3 dB to ours.',
    'radar': 'Photo + radar (exploratory): the authors’ weights. It reads the photo before atmospheric correction (13 bands) and a '
             'Sentinel-1 radar image. In our check it cleared only semi-transparent cloud. Under dense cloud the picture is blurry '
             'and should not be trusted: painting the cloud with the mean color already gave a large part of the gain, and '
             'radar from another place scored almost the same.',
    'three': '3 photos (exploratory): the authors’ weights. It reads surface reflectance from three dates, where the cloud sits in '
             'different places. With this input it met the criterion we had set, but with photos before atmospheric correction it '
             'turned orange and did not. So we claim neither that it removes thick cloud nor that it cannot.',
    'mixed': 'Each kind of model reads different data and has its own brightness scale. Compare shapes, not colors.'}


def stream(req):
    """Generator of page events. Models alternate update by update and share the seed, so they start from the same noise."""
    available = {m['id'] for m in engine.model_list() if m['available']}
    models = [m for m in req.get('models', ['official_nir', 'ours_nir']) if m in available]
    if not models:
        raise ValueError('Select at least one model.')
    method = req.get('method', 'mean4'); samples = METHODS[method]
    steps = int(req.get('steps', 4))
    if steps not in (4, 8, 16, 32):
        raise ValueError('Steps must be one of 4, 8, 16, 32.')
    cloudy, ref, ref_label, scene, eff_seed, notes = prepare(req)
    jobs = {m: Job(m, req, cloudy, ref, ref_label, steps) for m in models}
    used = {j.kind for j in jobs.values()}
    with_dates = [j for j in jobs.values() if j.kind in ('three', 'mix')]
    for j in with_dates[1:]:
        j.info.pop('figs')   # the same three photos are already shown
    if len(models) >= 2 and len(used) == 1:
        notes.insert(0, 'Both models start from the same input and the same noise (same seed), so their differences come from the weights.')
    is_s2 = req['source']['type'] == 'example' and scene is None   # the scores in NOTES are from these places
    notes += [NOTES[k] if is_s2 else NOTES[k].split(SCORE)[0].strip() for k in ('color', 'mix', 'photo', 'three', 'radar') if k in used and (is_s2 or k != 'photo')] + ([NOTES['mixed']] if len(used) > 1 else [])
    if scene is not None and 'color' in used:
        notes.append('PSNR here also counts the near-infrared band, which these two runs could not see. That alone lowers the score.')
    if steps != 4:
        notes.append(f'{steps} steps is not the paper setting ({" and ".join(sorted({str(PAPER_STEPS[k]) for k in used}))} steps). '
                     'The animation is smoother, but results and scores differ from the paper setting.')
    inp = to_uint8(cloudy)
    start = {'type': 'start', 'models': [jobs[m].info for m in models], 'samples': samples, 'steps': steps,
             'seed': eff_seed, 'member_seeds': [eff_seed + j * SEED_STEP for j in range(samples)], 'device': engine.device, 'notes': notes,
             'input': dict(zip(('rgb', 'nir'), split(inp))), 'ref': dict(zip(('rgb', 'nir'), split(ref))) if ref is not None else None,
             'ref_label': ref_label}
    if scene is not None:
        start['psnr_input'] = round(psnr4(inp, ref), 3)
    yield start
    t_all = time.time(); finals = {}
    while not engine.lock.acquire(timeout=1):   # another tab is using the model
        yield {'type': 'work', 'phase': 'wait'}
    try:
        for m in models:
            for f in jobs[m].uses:
                if f not in engine.models:
                    yield {'type': 'work', 'phase': 'load', 'model': m}
                    engine.model(f)
        total = {m: None for m in models}; secs = {m: 0.0 for m in models}
        for j in range(samples):
            before = dict.fromkeys(models, 0.0)   # seconds of the cleaning, shared out over the steps that follow
            for m in models:
                if jobs[m].kind == 'mix':
                    t0 = time.time(); who = CHOICES[m][0].split(' + ')[0]; part = f' · sample {j + 1} of {samples}' if samples > 1 else ''
                    for photo, k in jobs[m].clean(eff_seed + j * SEED_STEP):
                        yield {'type': 'work', 'phase': 'load', 'model': m, 'pill': f'Photo {photo} of 3',
                               'text': f'AI is running · {who} cleans photo {photo} of 3{part} · step {k} of {steps}'}
                    before[m] = (time.time() - t0) / jobs[m].steps
            gens = {m: jobs[m].generator(eff_seed + j * SEED_STEP) for m in models}
            for k in range(max(job.steps for job in jobs.values()) + 1):
                for m in models:
                    if k > jobs[m].steps:
                        continue
                    if k > 0:   # step 0 is only the starting noise
                        yield {'type': 'work', 'phase': 'compute', 'model': m, 'sample': j + 1, 'step': k}
                    t0 = time.time(); rec = next(gens[m]); dt = time.time() - t0 + (before[m] if k else 0); secs[m] += dt
                    ev = {'type': 'frame', 'model': m, 'sample': j + 1, 'step': k, 'sigma': round(rec['sigma'], 4), 'seconds': round(dt, 2)}
                    job = jobs[m]
                    ev['state'] = job.urls(job.view(rec['state']))
                    ev['estimate'] = job.urls(job.view(rec['estimate'])) if rec['estimate'] is not None else None
                    yield ev
                    if rec['final'] is not None:
                        total[m] = rec['final'] if total[m] is None else total[m] + rec['final']
                        mean8 = job.view(total[m] / (j + 1))
                        done = {'type': 'sample_done', 'model': m, 'sample': j + 1, 'samples': samples, 'mean': job.urls(mean8, split)}
                        if scene is not None:
                            done['psnr'] = round(psnr4(mean8, ref), 3)
                        yield done
        for m in models:
            finals[m] = jobs[m].view(total[m] / samples)
            yield {'type': 'model_done', 'model': m, 'seconds': round(secs[m], 1),
                   'psnr': round(psnr4(finals[m], ref), 3) if scene is not None else None}
    finally:
        engine.lock.release()
    if len(models) >= 2 and jobs[models[0]].kind == jobs[models[1]].kind:
        a, b = models[:2]
        diff = np.clip(np.abs(finals[a].astype(int) - finals[b].astype(int)) * 4, 0, 255).astype(np.uint8)
        yield {'type': 'diff', 'a': a, 'b': b, 'label': f'|{CHOICES[a][0].split(" (")[0]} − {CHOICES[b][0].split(" (")[0]}| ×4',
               'image': jobs[a].urls(diff, split), 'mean_abs': round(float(np.abs(finals[a].astype(float) - finals[b]).mean()), 2)}
    yield {'type': 'done', 'seconds': round(time.time() - t_all, 1)}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype='application/json; charset=utf-8'):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b)))
        self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path in ('/', '/index.html'):
            return self._send(200, (DEMO / 'static' / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        if self.path == '/api/examples':
            return self._send(200, [{**e, 'thumb': THUMBS.get(e['id'])} for e in EXAMPLES])
        if self.path == '/api/models':
            return self._send(200, {'device': engine.device, 'models': engine.model_list(), 'groups': GROUPS, 'methods': list(METHODS)})
        self._send(404, {'error': 'not found'})

    def do_HEAD(self):
        self.send_response(200 if self.path in ('/', '/index.html') else 404); self.end_headers()

    @staticmethod
    def _message(e):
        return 'Could not read the image file. Please upload a PNG or JPG.' if type(e).__name__ == 'UnidentifiedImageError' else f'{type(e).__name__}: {e}'

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
        except Exception as e:
            return self._send(400, {'error': self._message(e)})
        if self.path == '/api/run':
            try:
                return self._send(200, run(req))
            except Exception as e:   # show the reason in the page instead of a silent failure
                traceback.print_exc(); return self._send(400, {'error': self._message(e)})
        if self.path != '/api/stream':
            return self._send(404, {'error': 'not found'})
        self.send_response(200)
        self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8'); self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        events = stream(req)
        try:
            for ev in events:
                self.wfile.write((json.dumps(ev, ensure_ascii=False) + '\n').encode()); self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            sys.stderr.write('[demo] page stopped the run; GPU released\n')   # 'Stop' button or a closed tab
        except Exception as e:
            traceback.print_exc()
            try:
                self.wfile.write((json.dumps({'type': 'error', 'error': self._message(e)}, ensure_ascii=False) + '\n').encode())
            except OSError:
                pass
        finally:
            events.close()   # leaves engine.lock if the run was cut short

    def log_message(self, fmt, *args):
        sys.stderr.write('[demo] ' + fmt % args + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--port', type=int, default=7861)
    p.add_argument('--open', action='store_true', help='open the page in the browser'); a = p.parse_args()
    if not any(m['available'] for m in engine.model_list()):
        raise SystemExit('No model weights found. Run this first: python get_weights.py')
    thumbs()
    print(f'device {engine.device}; examples {len(EXAMPLES)}; open http://127.0.0.1:{a.port}', flush=True)
    server = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    if a.open:
        threading.Timer(1, webbrowser.open, [f'http://127.0.0.1:{a.port}']).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nstopped')
