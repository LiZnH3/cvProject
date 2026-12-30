"""Validate shared Task 2 input manifests against the FSC-147 point annotations."""
import csv
import hashlib
from pathlib import Path
from prepare import ROOT, META, read

PACK = Path('../Task2_all')
BINS = [(7,20),(21,50),(51,100),(101,200)]


def load_shared():
    ann = read(ROOT / META[2])
    labels = dict(line.split(maxsplit=1) for line in (ROOT / META[1]).read_text(encoding='utf-8-sig').splitlines() if line.strip())
    result = {}
    ids = {}
    for split, size in [('dev30',30), ('dev40',40), ('test200',200)]:
        rows = []
        with (PACK / f'{split}.csv').open(encoding='utf-8-sig') as stream:
            for r in csv.DictReader(stream):
                name = r['id']+'.jpg'
                if not r['id'].isdigit() or r['image'] != 'images/'+name or labels[name] != r['label']:
                    raise ValueError(r)
                digest = hashlib.sha256((PACK / r['image']).read_bytes()).hexdigest()
                if digest != r['sha256']:
                    raise ValueError(f'Image checksum mismatch: {name}')
                rows.append(dict(id=r['id'], image=name, prompt=r['label'], sha256=digest, gt=len(ann[name]['points'])))
        ids[split] = {r['sha256'] for r in rows}
        if len(rows) != size or len(ids[split]) != size:
            raise ValueError(split)
        result[split] = rows
    if not ids['dev30'] < ids['dev40'] or ids['dev40'] & ids['test200']:
        raise ValueError('Invalid split overlap')
    return result

if __name__ == '__main__':
    for name, rows in load_shared().items():
        print(name, len(rows), min(r['gt'] for r in rows), max(r['gt'] for r in rows), [sum(lo<=r['gt']<=hi for r in rows) for lo,hi in BINS])
