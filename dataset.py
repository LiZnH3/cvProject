"""FSC-147 loader. Run python -m src.dataset --download --split val."""
import argparse
import json

from pathlib import Path
from uuid import uuid4
from urllib.parse import quote

from PIL import Image

BASE = 'https://huggingface.co/datasets/isentropic/FSC147/resolve/main'
ROOT = Path('data/FSC147_384_V2')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_classes(path):
    classes = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            name, label = line.strip().split(maxsplit=1)
            classes[name] = label
    return classes


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert('RGB')


class FSC147Dataset:
    """Cache annotations on construction and RGB images on first access."""
    def __init__(self, root=ROOT, split='val', download=False, base_url=BASE):
        if split not in ('train', 'val', 'test'):
            raise ValueError('split must be train, val or test')
        self.root = Path(root)
        self.split = split
        self.download = download
        self.base_url = base_url.rstrip('/')
        self.image_ids = self._load('Train_Test_Val_FSC_147.json', read_json)[split]
        self.categories = self._load('ImageClasses_FSC147.txt', read_classes)
        self.annotations = self._load('annotation_FSC147_384.json', read_json)
        for name in self.image_ids:
            if Path(name).name != name or ':' in name or not name.lower().endswith('.jpg'):
                raise ValueError(f'Invalid image name: {name}')
            if name not in self.categories or 'points' not in self.annotations.get(name, {}):
                raise ValueError(f'Missing label or points: {name}')

    def _load(self, relative, reader):
        path = self.root / relative
        if path.is_file():
            return reader(path)
        if not self.download:
            raise FileNotFoundError(f'{path} missing. Set download=True or use --download.')
        import requests
        url = f'{self.base_url}/{quote(relative)}'
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            print(f'Downloading {relative}', flush=True)
            with requests.get(url, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with path.with_name(uuid4().hex + '.part').open('xb') as out:
                    tmp = Path(out.name)
                    for chunk in response.iter_content(1024 * 1024):
                        out.write(chunk)
            value = reader(tmp)
            tmp.replace(path)
            return value
        except requests.RequestException as exc:
            raise RuntimeError(f'Download failed: {url}. Check network or use --base-url.') from exc
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def __len__(self):
        return len(self.image_ids)

    def metadata(self, index):
        name = self.image_ids[index]
        points = self.annotations[name]['points']
        return dict(image_id=name, image_path=str(self.root / 'images_384_VarV2' / name),
                    category=self.categories[name], points=points, gt_count=len(points))

    def __getitem__(self, index):
        item = self.metadata(index)
        item['image'] = self._load('images_384_VarV2/' + item['image_id'], read_rgb)
        return item


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='val')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--base-url', default=BASE)
    parser.add_argument('--limit', type=int, default=1, help='Images to read. 0 for metadata only.')
    parser.add_argument('--all', action='store_true', help='Read all images in this split')
    args = parser.parse_args()
    ds = FSC147Dataset(args.root, args.split, args.download, args.base_url)
    print(f'{ds.split}: {len(ds)} images')
    for i in range(len(ds) if args.all else min(args.limit, len(ds))):
        sample = ds[i]
        print(i, sample['image_id'], sample['category'], sample['gt_count'], sample['image'].size)

