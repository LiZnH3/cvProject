"""Download the image-only SAM 3 checkpoint and a reproducible FSC-147 subset."""
import argparse
import json
import os
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path('data/FSC147')
IMAGES = 'images_384_VarV2'
META = ['Train_Test_Val_FSC_147.json', 'ImageClasses_FSC147.txt', 'annotation_FSC147_384.json']


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def fetch(name):
    import requests
    from requests.adapters import HTTPAdapter, Retry
    target = ROOT / name
    if target.is_file():
        return
    host = os.getenv('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')
    url = f'{host}/datasets/isentropic/FSC147/resolve/main/{name}'
    with requests.Session() as session:
        session.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
        resp = session.get(url, timeout=(12, 120))
        resp.raise_for_status()
        if name.endswith('.jpg') and not resp.content.startswith(b'\xff\xd8'):
            raise ValueError(f'Invalid JPEG: {name}')
        if name.endswith('.json'):
            resp.json()
        tmp = target.with_suffix('.part')
        tmp.write_bytes(resp.content)
        tmp.replace(target)


def select(split, classes, ann, n, seed):
    names = sorted(split)
    random.Random(seed).shuffle(names)
    if not 0 <= n <= len(names):
        raise ValueError(f'Expected 0..{len(names)} samples')
    rows = []
    for name in names[:n or None]:
        if not name.endswith('.jpg') or not name[:-4].isdigit():
            raise ValueError(name)
        rows.append(dict(image=name, prompt=classes[name], gt=len(ann[name]['points'])))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['model', 'data', 'all'])
    p.add_argument('--dev', type=int, default=30)
    p.add_argument('--test', type=int, default=200)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--ms-data', help='ModelScope dataset ID with the original FSC147 layout')
    p.add_argument('--offline', action='store_true', help='Build manifests from existing data')
    args = p.parse_args()
    if args.what != 'data' and not args.offline:
        from modelscope import snapshot_download
        snapshot_download('facebook/sam3', local_dir='models/sam3', allow_patterns=['*.json', '*.txt', '*.safetensors', 'LICENSE'])
    if args.what == 'model':
        return
    (ROOT / IMAGES).mkdir(parents=True, exist_ok=True)

    def download(files):
        if args.offline:
            return
        if args.ms_data:
            from modelscope import snapshot_download
            snapshot_download(args.ms_data, repo_type='dataset', local_dir=str(ROOT), allow_patterns=files)
        else:
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(fetch, files))

    download(META)
    splits = read(ROOT / META[0])
    classes = dict(line.split(maxsplit=1) for line in (ROOT / META[1]).read_text(encoding='utf-8-sig').splitlines() if line.strip())
    ann = read(ROOT / META[2])
    if set(splits['val']) & set(splits['test']):
        raise ValueError('Overlapping splits')
    for subset, key, n in [('dev', 'val', args.dev), ('test', 'test', args.test)]:
        rows = select(splits[key], classes, ann, n, args.seed)
        files = [f"{IMAGES}/{r['image']}" for r in rows]
        print(subset, len(rows), 'GT range', min(r['gt'] for r in rows), max(r['gt'] for r in rows), flush=True)
        download(files)
        for file in files:
            if not (ROOT / file).is_file():
                raise FileNotFoundError(file)
        (ROOT / f'{subset}.json').write_text(json.dumps(rows, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
