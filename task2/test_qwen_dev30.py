"""Local-only adapter tests. A fake transport replaces every HTTP call."""
import base64
import csv
import hashlib
from pathlib import Path
import tempfile
import unittest
from argparse import Namespace
from unittest.mock import patch, Mock
from contextlib import redirect_stdout
from io import StringIO

import qwen_dev30 as d
from dev30_summary import summarize


class TestDev30(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pack = self.root / "fixture"
        inputs = self.pack / "input"
        scoring = self.pack / "scoring"
        (inputs / "images").mkdir(parents=True)
        scoring.mkdir()
        with (inputs / "dev30.csv").open("w", newline="") as manifest, \
             (inputs / "dev30_predictions.csv").open("w", newline="") as template, \
             (scoring / "dev30_answers.csv").open("w", newline="") as answers:
            items, preds, truth = map(csv.writer, (manifest, template, answers))
            items.writerow(["id", "image", "label", "sha256"])
            preds.writerow(d.FIELDS)
            truth.writerow(["id", "label", "count", "bin"])
            # The transport is mocked. Unique byte strings test the input hashes.
            for i in range(30):
                data = f"synthetic-image-{i}".encode()
                name = f"images/{i}.jpg"
                (inputs / name).write_bytes(data)
                items.writerow([i, name, "test birds", hashlib.sha256(data).hexdigest()])
                preds.writerow([i] + [""] * (len(d.FIELDS) - 1))
                truth.writerow([i, "test birds", 12 if i < 15 else 13, "7-20"])
        self.args = Namespace(input=inputs, out=self.root / "run", env=self.root / ".env",
                              run=True, retry_failed=False, limit=30)
        self.args.env.write_text("DASHSCOPE_API_KEY=offline-unit-test-value\n")
        self.jpeg = (inputs / "images/0.jpg").read_bytes()
        self.testrow = {"jpeg": self.jpeg, "label": "flamingos"}
        self.post = patch("qwen_dev30.requests.post").start()
        self.addCleanup(patch.stopall)
        self.post.return_value = Mock(status_code=200)
        self.post.return_value.json.return_value = {
            "model": d.PARAMS["model"], "finish_reason":"stop",
            "usage":{"prompt_tokens":100, "completion_tokens":20, "total_tokens":120,
                     "prompt_tokens_details":{"cached_tokens":50}},
            "choices":[{"message":{"content":"13", "reasoning_content":"private"},"finish_reason":"stop"}]}

    def test_image_and_prompt_only(self):
        data = d.request_body(self.jpeg,"flamingos")
        self.assertEqual(set(data), set(d.PARAMS)|{"messages"})
        self.assertEqual(len(data["messages"]),1)
        self.assertEqual(data["messages"][0]["role"],"user")
        image,prompt=data["messages"][0]["content"]
        self.assertEqual(base64.b64decode(image["image_url"]["url"].split(",")[1]),self.jpeg)
        self.assertEqual(prompt["text"],d.PROMPT.format(label="flamingos"))
        self.assertEqual(prompt["text"], 'Count the visible instances of the category "flamingos" '
                         'in this image. Count each instance once. Return only a non-negative integer.')

    def test_parse(self):
        good=d.infer(self.testrow,"offline")
        self.assertEqual(good["pred"],13)
        self.assertNotIn("private",str(good))
        self.assertAlmostEqual(good["estimated_cny"],0.000099)
        response=self.post.return_value.json.return_value["choices"][0]
        for answer in ("-9","count: 2","",None,"4.0","false"):
            response["message"]["content"]=answer
            self.assertNotIn("pred",d.infer(self.testrow,"offline"))
        response["message"]["content"]="0"
        self.assertEqual(d.infer(self.testrow,"offline")["pred"],0)
        response["finish_reason"]="length"
        self.assertNotIn("pred",d.infer(self.testrow,"offline"))

    def test_resume_and_incomplete_scoring(self):
        with redirect_stdout(StringIO()):
            self.args.limit=1
            d.execute(self.args)
            f=self.args.out/"dev30_predictions.csv"
            with self.assertRaises(ValueError):
                summarize(self.pack,f,self.root)
            self.args.limit=30
            d.execute(self.args)
            d.execute(self.args)
        self.assertEqual(self.post.call_count,30)
        self.assertTrue(all("scoring" not in str(c.kwargs["json"]) for c in self.post.call_args_list))
        with f.open() as stream:
            values=list(csv.DictReader(stream))
        self.assertEqual([r["id"] for r in values],[i["id"] for i in d.samples(self.args.input)])
        self.assertTrue(all(r["status"]=="ok" for r in values))
        stats = summarize(self.pack, f, self.root, "CNY")
        self.assertEqual(stats["n"], 30)
        self.assertEqual(stats["mae"], 0.5)
        self.assertAlmostEqual(stats["rmse"], 0.5 ** 0.5)
        self.assertEqual(stats["exact_count"], 15)
        for f in self.args.out.glob("responses/*.json"):
            self.assertNotIn("offline-unit-test-value",f.read_text())

    def test_changed_image_stops_before_request(self):
        (self.args.input / "images/29.jpg").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Image mismatch"):
            d.execute(self.args)
        self.post.assert_not_called()

    def test_bad_key_stops(self):
        self.post.return_value=Mock(status_code=401)
        self.post.return_value.json.return_value={"error":{"type":"invalid_authentication_error"}}
        with self.assertRaises(SystemExit), redirect_stdout(StringIO()):
            d.execute(self.args)
        self.assertEqual(self.post.call_count,1)
        with (self.args.out/"dev30_predictions.csv").open() as stream:
            first=next(csv.DictReader(stream))
        self.assertEqual(first["status"],"failed")
        self.assertEqual(first["pred"],"")


if __name__=="__main__":
    unittest.main()
