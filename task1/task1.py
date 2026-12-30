"""SAM 3 zero-shot counting on FSC-147. Run from the project root."""
import argparse
import colorsys
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from prepare import ROOT, IMAGES, read

GRID = [i / 10 for i in range(1, 10)]
MODEL = Path('models/sam3')


def metrics(rows):
    gt = np.array([r['gt'] for r in rows])
    delta = np.array([r['pred'] for r in rows]) - gt
    err = abs(delta)
    pos = gt > 0
    return dict(n=len(rows), MAE=err.mean(), RMSE=np.sqrt((err**2).mean()),
                accuracy_pct=100*(err == 0).mean(),
                MAPE_pct=100*(err[pos]/gt[pos]).mean() if pos.any() else None,
                MAPE_n=int(pos.sum()), bias=delta.mean(), under=int((delta < 0).sum()),
                over=int((delta > 0).sum()), above_capacity=sum(r['gt'] > r['queries'] for r in rows),
                mean_seconds=np.mean([r['seconds'] for r in rows]),
                peak_MiB=max(r['peak_MiB'] for r in rows))


def table(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


class Counter:
    def __init__(self, size):
        import torch
        from transformers import Sam3Model, Sam3Processor
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required. Check the PyTorch environment.')
        self.processor = Sam3Processor.from_pretrained(MODEL, local_files_only=True)
        self.model = Sam3Model.from_pretrained(MODEL, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
        self.size = size

    def predict(self, image, prompt):
        import torch
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            inputs = self.processor(images=image, text=prompt, size={'height': self.size, 'width': self.size}, return_tensors='pt')
            inputs = {k: v.cuda() for k, v in inputs.items() if k in ('input_ids', 'attention_mask', 'pixel_values')}
            outputs = self.model(**inputs)
            scores = outputs.pred_logits[0].float().sigmoid()
            if outputs.presence_logits is not None:
                scores = scores * outputs.presence_logits[0].float().sigmoid()
            scores = scores.flatten().cpu()
            if not torch.isfinite(scores).all():
                raise ValueError('Nonfinite SAM scores')
            ids = torch.where(scores > min(GRID))[0]
            ids = ids[scores[ids].argsort(descending=True)]
            # Keep interpolation off the GPU for crowded scenes. Pack 8 pixels per byte.
            packed = []
            for chunk in ids.split(8):
                if not chunk.numel():
                    continue
                probs = outputs.pred_masks[0, chunk].cpu().float().sigmoid()
                resized = torch.nn.functional.interpolate(probs[:, None], image.size[::-1], mode='bilinear', align_corners=False)
                packed.append(np.packbits((resized[:, 0] > .5).numpy(), axis=-1))
            masks = np.concatenate(packed) if packed else np.empty((0, image.height, (image.width+7)//8), dtype=np.uint8)
            torch.cuda.synchronize()
            return dict(scores=scores[ids].numpy(), queries=len(scores), masks=masks,
                        seconds=time.perf_counter()-start, peak_MiB=torch.cuda.max_memory_allocated()/2**20)


def visualize(image, packed, scores, title, path):
    scale = max(1., 1280/max(image.size))
    out = image.resize(tuple(round(v*scale) for v in image.size))
    labels = []
    for i, (bits, score) in enumerate(zip(packed, scores), 1):
        mask = np.unpackbits(bits, axis=-1, count=image.width)
        y, x = np.nonzero(mask)
        if not len(x):
            continue
        color = tuple(int(v*255) for v in colorsys.hsv_to_rgb((i*.618)%1, .85, 1))
        m = Image.fromarray(mask*255).resize(out.size, Image.Resampling.NEAREST)
        box = m.getbbox()
        crop = m.crop(box)
        alpha = np.where(np.asarray(crop.filter(ImageFilter.MinFilter(3))), 85, np.asarray(crop)).astype('uint8')
        out.paste(color, box, Image.fromarray(alpha))
        j = ((x-x.mean())**2 + (y-y.mean())**2).argmin()
        labels.append((x[j]*scale, y[j]*scale, str(i) if len(scores)>30 else f'{i} {score:.2f}'))
    canvas = Image.new('RGB', (out.width, out.height+42), '#132437')
    canvas.paste(out, (0, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), title, font=ImageFont.load_default(size=19), fill='white')
    font = ImageFont.load_default(size=15)
    # Duplicate detections often have the same center. Offset colliding IDs
    # and connect them to their mask instead of drawing one atop another.
    placed = []
    for x, y, label in labels:
        w = draw.textlength(label, font=font)/2 + 4
        for radius in range(0, max(out.size), 22):
            for dx, dy in ((0, -1), (0, 1), (1, 0), (-1, 0), (1, 1), (-1, -1)):
                a = min(max(x+radius*dx, w), out.width-w)
                b = min(max(y+radius*dy, 11), out.height-11)
                if all(abs(a-u) >= w+half or abs(b-v) >= 21 for u,v,half,_ in placed):
                    break
            else:
                continue
            break
        if radius:
            draw.line((x, y+42, a, b+42), fill='black', width=3)
            draw.line((x, y+42, a, b+42), fill='white', width=1)
        placed.append((a, b, w, label))
    for a, b, _, label in placed:
        draw.text((a, b+42), label, font=font, anchor='mm', fill='white', stroke_width=2, stroke_fill='black')
    canvas.save(path, format="JPEG", quality=93)


def choose(summary):
    return min(summary, key=lambda r: (r['MAE'], r['RMSE'], abs(r['threshold']-.5)))['threshold']


def plot_sweep(summary, best, path):
    canvas = Image.new('RGB', (1140, 640), '#f5f8fc')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    draw.text((32, 18), f"FSC-147   /   SAM 3     /     Validation n={summary[0]['n']}     /     Selected threshold {best}",
              font=ImageFont.load_default(size=24), fill='#132437')
    for i, (field, title) in enumerate([('MAE', 'MAE'), ('RMSE', 'RMSE'),
                                         ('accuracy_pct', 'Exact match (%)'), ('MAPE_pct', 'MAPE (%)')]):
        x, y = 88 + 550*(i%2), 110 + 280*(i//2)
        draw.text((x, y-36), title, font=font, fill='#132437')
        values = [r[field] for r in summary]
        if None in values:
            continue
        top = max(1, max(values)*1.1)
        for j in range(5):
            h = y+j*46
            draw.line((x, h, x+448, h), fill='#ccd8e4')
            draw.text((x-10, h), f'{top*(4-j)/4:.1f}', anchor='rm', font=font, fill='#46576c')
        points = [(x+j*56, y+184*(1-v/top)) for j, v in enumerate(values)]
        draw.line(points, fill='#09786d', width=3)
        for (px, py), row in zip(points, summary):
            t = row['threshold']
            color = '#c44a17' if t == best else '#09786d'
            draw.ellipse((px-5, py-5, px+5, py+5), fill=color)
            draw.text((px, y+202), str(t), font=font, anchor='mm', fill=color)
    canvas.save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('split', choices=['dev', 'test', 'single', 'dev30', 'dev40', 'test200'])
    p.add_argument('--image', type=Path)
    p.add_argument('--prompt')
    p.add_argument('--size', type=int, default=1008, choices=[1008, 840, 560])
    p.add_argument('--limit', type=int)
    p.add_argument('--vis', type=int, default=5, help='number of visualizations, -1 for all')
    p.add_argument('--out', type=Path, default=Path('runs'))
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error('limit must be positive')
    base = args.out / str(args.size)
    shared = args.split in ('dev30', 'dev40', 'test200')
    if shared:
        from shared_data import PACK, BINS, load_shared
        manifests = load_shared()
        base = base / 'task2_all'
    single = args.split == 'single'
    if shared:
        samples = manifests[args.split][:args.limit]
    elif single:
        if not args.image or not args.prompt:
            p.error('single requires --image and --prompt')
        samples = [dict(image=str(args.image), prompt=args.prompt, gt=None)]
    else:
        samples = read(ROOT / f'{args.split}.json')[:args.limit]
    dest = base / (args.split + (f'_{args.limit}' if args.limit else ''))
    dest.mkdir(parents=True, exist_ok=True)
    thresholds = GRID
    if args.split in ('test200', 'dev30'):
        choice = read(base / 'dev40/selected.json')
        if choice['dev'] != manifests['dev40']:
            p.error('Shared dev40 changed. Run dev40 again.')
        if args.split == 'test200':
            thresholds = [choice['threshold']]
    if args.split == 'test':
        choice = read(base / 'dev/selected.json')
        if choice['dev'] != read(ROOT / 'dev.json'):
            p.error('Dev set changed. Run dev again.')
        thresholds = [choice['threshold']]
    cache = base / 'cache'
    cache.mkdir(exist_ok=True)
    model = None
    rows = {t: [] for t in thresholds}
    records = []
    for i, sample in enumerate(samples, 1):
        path = Path(sample['image']) if single else ROOT / IMAGES / sample['image']
        if shared:
            path = PACK / 'images' / sample['image']
        key = hashlib.sha256(path.read_bytes()+sample['prompt'].encode()).hexdigest()
        file = cache / f'{key}.npz'
        if not file.exists():
            model = model or Counter(args.size)
            result = model.predict(Image.open(path).convert('RGB'), sample['prompt'])
            temp = file.with_suffix('.tmp.npz')
            np.savez_compressed(temp, **result)
            temp.replace(file)
        with np.load(file) as data:
            scores = data['scores']
            info = {k: data[k].item() for k in ('queries', 'seconds', 'peak_MiB')}
        records.append((path, file))
        for t in thresholds:
            pred = int((scores > t).sum())
            rows[t].append(dict(**sample, threshold=t, pred=pred, error=None if single else pred-sample['gt'], **info, cache=file.name))
        print(f"[{i}/{len(samples)}] {path.name} {sample['prompt']} GT={sample['gt']} counts={[rows[t][-1]['pred'] for t in thresholds]}", flush=True)
    table(dest/'predictions.csv', [r for group in rows.values() for r in group])
    best = .5 if single else thresholds[0]
    if not single:
        summary = [dict(threshold=t, **metrics(group)) for t, group in rows.items()]
        table(dest/'metrics.csv', summary)
        best = choice['threshold'] if args.split == 'dev30' else choose(summary)
        if args.split in ('dev', 'dev40', 'dev30'):
            plot_sweep(summary, best, dest/'thresholds.png')
        print(json.dumps(next(r for r in summary if r['threshold']==best), indent=2))
        if args.split in ('dev', 'dev40') and not args.limit:
            (dest/'selected.json').write_text(json.dumps(dict(threshold=best, dev=samples)), encoding='utf8')
        groups = []
        for low, high in (BINS if shared else [(0, 9), (10, 99), (100, 200), (201, float('inf'))]):
            group = [r for r in rows[best] if low <= r['gt'] <= high]
            if group:
                groups.append(dict(range=f'{low}-{high}', threshold=best, **metrics(group)))
        table(dest/'density.csv', groups)
        if shared:
            table(dest/'fixed.csv', rows[best])
            table(dest/f'{args.split}_predictions.csv', [
                dict(id=r['id'], pred=r['pred'], latency_ms=round(r['seconds']*1000, 3),
                     input_tokens='', output_tokens='', cost='', status='ok') for r in rows[best]])
    for i, (path, file) in enumerate(records):
        if args.vis >= 0 and i >= args.vis:
            break
        r = rows[best][i]
        n = r['pred']
        title = f"{r['prompt']}    pred {n}    GT {r['gt']}    threshold {best}"
        with np.load(file) as data:
            visualize(Image.open(path).convert('RGB'), data['masks'][:n], data['scores'][:n], title, dest/f'{path.stem}.jpg')
            table_scores = [dict(id=j+1, score=float(s)) for j, s in enumerate(data['scores'][:n])]
            if table_scores:
                table(dest/f'{path.stem}_scores.csv', table_scores)
    print('Saved:', dest)


if __name__ == '__main__':
    main()


