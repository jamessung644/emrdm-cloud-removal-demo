"""Download the model weights (Python standard library only).

    python get_weights.py              # our reproduction, 157 MB, from this repository's GitHub release
    python get_weights.py --official   # also the EMRDM authors' weights, 626 MB, from the authors' Google Drive

Every file is checked against a SHA-256 hash before it is used.
"""
import argparse, hashlib, sys, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = 'jamessung644/emrdm-cloud-removal-demo'
OURS = {
    'path': ROOT / 'demo' / 'models' / 'ours_s3407_ema_only.ckpt', 'bytes': 156572739,
    'url': f'https://github.com/{REPO}/releases/download/v1.0/ours_s3407_ema_only.ckpt',
    'page': f'https://github.com/{REPO}/releases/tag/v1.0',
    'sha256': 'fc29fb660edcb97f6d48168d50d44bb9e1972dad365521388a09928d9bdedb98'}
OFFICIAL = {
    'path': ROOT / 'assets' / 'cuhk-cr1.ckpt', 'bytes': 626290982,
    'url': 'https://drive.usercontent.google.com/download?id=1SlRGExb8U1BKlNrvxyLPBsc4qBeC1JB2&export=download&confirm=t',
    'page': 'https://drive.google.com/file/d/1SlRGExb8U1BKlNrvxyLPBsc4qBeC1JB2/view',
    'sha256': 'dece47b512f9c5ac0aa2674b46905b50a40e040a43a6bf3c1e7207a00a4cb776'}


def fetch(item):
    path = item['path']
    if path.exists() and path.stat().st_size == item['bytes']:
        print(f'{path.name}: already here')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    digest, done = hashlib.sha256(), 0
    print(f"{path.name}: downloading {item['bytes'] / 1e6:.0f} MB")
    try:
        with urllib.request.urlopen(item['url'], timeout=60) as response, open(part, 'wb') as out:
            while chunk := response.read(1 << 20):
                out.write(chunk); digest.update(chunk); done += len(chunk)
                print(f"\r  {done / 1e6:6.0f} MB  {100 * done / item['bytes']:3.0f}%", end='', flush=True)
        print()
    except (urllib.error.URLError, OSError) as e:
        part.unlink(missing_ok=True)
        raise SystemExit(f"\nDownload failed ({e}).\nDownload the file by hand from {item['page']}\nand save it as {path}")
    if digest.hexdigest() != item['sha256']:
        part.unlink(missing_ok=True)
        raise SystemExit(f"The downloaded file is not the expected one (wrong SHA-256).\nDownload it by hand from {item['page']}\nand save it as {path}")
    part.replace(path)
    print(f'  saved and checked: {path.relative_to(ROOT)}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Download the EMRDM demo weights.')
    p.add_argument('--official', action='store_true', help="also download the EMRDM authors' weights (626 MB)")
    a = p.parse_args()
    fetch(OURS)
    if a.official:
        fetch(OFFICIAL)
