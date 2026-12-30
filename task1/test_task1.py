import io
import unittest

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from prepare import select
from task1 import Counter, choose, metrics, visualize


class Tests(unittest.TestCase):
    def test_metrics(self):
        rows = [dict(gt=g, pred=p, queries=200, seconds=1, peak_MiB=1)
                for g, p in [(0, 1), (10, 8), (205, 200), (40, 40)]]
        m = metrics(rows)
        self.assertEqual(m['above_capacity'], 1)
        self.assertEqual(m['MAE'], 2)
        self.assertAlmostEqual(m['RMSE'], (30/4)**.5)
        self.assertEqual(m['accuracy_pct'], 25)
        self.assertAlmostEqual(m['MAPE_pct'], 100*(.2+5/205)/3)
        self.assertIsNone(metrics(rows[:1])['MAPE_pct'])

    def test_choice(self):
        self.assertEqual(choose([dict(threshold=t, MAE=m, RMSE=r) for t,m,r in
                                 [(.3,1,2), (.5,1,2), (.7,2,3)]]), .5)

    def test_dataset(self):
        self.assertEqual(select(['1.jpg'], {'1.jpg':'red apples'}, {'1.jpg':{'points':[[0,1]]}}, 0, 42),
                         [dict(image='1.jpg', prompt='red apples', gt=1)])

    def test_masks(self):
        import torch
        from contextlib import nullcontext
        image = Image.new('RGB', (203, 100))
        model = Counter.__new__(Counter)
        model.size = 1008
        model.processor = lambda **kw: {}
        for count in [0, 48, 200]:
            logits = torch.full((1,200), -10.)
            logits[0,:count] = 4.
            model.model = lambda **kw: SimpleNamespace(pred_logits=logits, presence_logits=torch.tensor([[0.]]), pred_masks=torch.ones(1,200,3,3))
            with patch('torch.cuda.synchronize'), patch('torch.cuda.reset_peak_memory_stats'), patch('torch.cuda.max_memory_allocated', return_value=0), patch('torch.autocast', return_value=nullcontext()):
                result = model.predict(image, 'dots')
            self.assertEqual(len(result['scores']), count)
            self.assertTrue((result['scores'] < .5).all())
            self.assertEqual(result['masks'].shape, (count,100,26))
            with io.BytesIO() as stream:
                visualize(image, result['masks'][:1], result['scores'][:1], 'test', stream)
                stream.seek(0)
                with Image.open(stream) as img:
                    img.verify()


if __name__ == '__main__':
    unittest.main()
