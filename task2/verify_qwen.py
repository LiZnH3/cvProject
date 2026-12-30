"""Cross-check the team's fixed Dev30 files and Qwen logs offline. No files written."""
import argparse
import csv
import hashlib
import json
import math
import re
from decimal import Decimal
from pathlib import Path
from statistics import mean


MODEL = "qwen3.8-flash"
ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
PARAMS = {"model": MODEL, "enable_thinking": False, "temperature": 0, "max_tokens": 64}
PROMPT = ('Count the visible instances of the category "{label}" in this image. '
          'Count each instance once. Return only a non-negative integer.')
MANIFEST = "611884c214afe42e659c53bc959879a2ca3a1e55b0bf1c81cef8f4eb3ae0a4c9"
ANSWERS = "1fa0739b985bd25c4a946445821d10dd568f85d7c42659b38203a23a6d7d751a"


def check(ok, context):
    if not ok:
        raise ValueError(context)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        check(len(set(cols)) == len(cols), f"{path.name}: duplicate column")
        rows = list(reader)
    check(all(None not in r and None not in r.values() for r in rows), f"{path.name}: malformed row")
    result = {r["id"]: r for r in rows}
    check(len(rows) == len(result) == 30, f"{path.name}: expected 30 unique IDs")
    return result


def value(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def same(actual, expected, context):
    if isinstance(expected, (float, Decimal)):
        ok = type(actual) in (int, float, Decimal) and math.isclose(
            actual, expected, abs_tol=1e-12, rel_tol=1e-12)
    else:
        ok = type(actual) is type(expected) and actual == expected
    check(ok, f"{context}: expected {expected}, got {actual}")


def verify_group(entries, stats, group):
    err = [r["signed_error"] for r in entries]
    expected = dict(n=len(err), mae=mean(map(abs, err)), rmse=math.sqrt(mean(x*x for x in err)),
                    exact_count=err.count(0), exact_accuracy=err.count(0)/len(err),
                    signed_bias=float(mean(err)))
    expected["mae"] = float(expected["mae"])
    for k in ("latency_ms", "input_tokens", "output_tokens", "cost"):
        seq = [r[k] for r in entries if r[k] is not None]
        expected[k+"_n"] = len(seq)
        if k == "latency_ms":
            expected["mean_latency_ms"] = float(mean(seq)) if len(seq) == len(err) else None
        else:
            expected["total_"+k] = sum(seq) if len(seq) == len(err) else None
        if 0 < len(seq) < len(err):
            expected["known_"+k+"_subtotal"] = float(sum(seq))
    expected["total_tokens"] = (expected["total_input_tokens"] + expected["total_output_tokens"]
                                if None not in (expected["total_input_tokens"], expected["total_output_tokens"])
                                else None)
    for k, x in expected.items():
        same(stats[k], x, f"{group}.{k}")
    return expected


def verify(out, data):
    manifest, answers = data/"input/dev30.csv", data/"scoring/dev30_answers.csv"
    check(digest(manifest) == MANIFEST and digest(answers) == ANSWERS, "Dev30 input or answer file changed")
    inputs, truth = table(manifest), table(answers)
    predictions, detail = table(out/"dev30_predictions.csv"), table(out/"per_image.csv")
    check(inputs.keys() == truth.keys() == predictions.keys() == detail.keys(), "CSV ID set mismatch")
    check({p.stem for p in (out/"responses").glob("*.json")} == set(inputs), "Response ID set mismatch")
    settings = value(out/"config.json") if (out/"config.json").is_file() else None
    if settings:
        same(settings["input_sha256"], MANIFEST, "config.input_sha256")
        same(settings["prompt"], PROMPT, "config.prompt")
        same(settings["token_rates_cny_per_million"], {"input":0.8, "cache_hit":0.1, "output":2.7}, "config.rates")
    rows, retries = [], 0
    for key, item in inputs.items():
        path = data/"input"/item["image"]
        record = value(out/"responses"/f"{key}.json")
        check(item["image"] == f"images/{key}.jpg" and digest(path) == item["sha256"], f"{key}: JPEG checksum")
        for field in ("id", "label", "sha256"):
            same(record[field], item[field], f"{key}.{field}")
        same(record["prompt"], PROMPT.format(label=item["label"]), f"{key}.prompt")
        for field, expected in (("endpoint", ENDPOINT), ("parameters", PARAMS)):
            same(record[field], expected, f"{key}.{field}")
            if settings is not None:
                same(settings[field], expected, f"config.{field}")
        attempts = record["attempts"]
        check(attempts and all(a["status"] != "ok" for a in attempts[:-1]), f"{key}: missing or repeated success")
        retries += len(attempts)-1
        a = attempts[-1]
        check(a["status"] == "ok" and a["http"] == 200 and a["finish_reason"] == "stop", f"{key}: incomplete reply")
        check(re.fullmatch(re.escape(MODEL) + r"(-[0-9-]+)?", a["response_model"]), f"{key}: wrong model")
        text = a["answer"].strip()
        check(re.fullmatch(r"[0-9]+", text), f"{key}: noninteger response")
        pred, gt = int(text), int(truth[key]["count"])
        same(a["pred"], pred, f"{key}.logged prediction")
        same(truth[key]["label"], item["label"], f"{key}.answer label")
        low, high = map(int, truth[key]["bin"].split("-"))
        check(low <= gt <= high, f"{key}: incorrect bin")
        usage = a.get("usage") or {}
        cost = a.get("estimated_cny")
        actual = dict(pred=pred, status="ok", latency_ms=a["latency_ms"],
                      input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                      cost=Decimal(f"{cost:.8f}") if cost is not None else None)
        for k in ("latency_ms", "input_tokens", "output_tokens"):
            v = actual[k]
            check(v is None or (type(v) is int and v >= 0), f"{key}: bad {k}")
        if usage.get("total_tokens") is not None:
            same(usage["total_tokens"], actual["input_tokens"] + actual["output_tokens"], f"{key}.total_tokens")
        n, m = actual["input_tokens"], actual["output_tokens"]
        if n is not None and m is not None:
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            check(type(cached) is int and 0 <= cached <= n, f"{key}: bad cache count")
            expected_cost = Decimal(8*n - 7*cached + 27*m) / 10_000_000
            same(cost, expected_cost, f"{key}.estimated_cny")
        else:
            same(cost, None, f"{key}.estimated_cny")
        specific = dict(label=item["label"], bin=truth[key]["bin"], truth=gt,
                        signed_error=pred-gt, abs_error=abs(pred-gt), exact=int(pred == gt))
        for name, csvrow, expected in (("predictions", predictions[key], actual),
                                       ("per_image", detail[key], {**actual, **specific})):
            for k, v in expected.items():
                got = csvrow[k]
                if k == "cost" and v is not None:
                    got = Decimal(got)
                else:
                    v = "" if v is None else str(v)
                same(got, v, f"{key}.{name}.{k}")
        rows.append({**actual, **specific})

    summary = value(out/"summary.json")
    stats = verify_group(rows, summary, "all")
    if stats["cost_n"]:
        same(summary["currency"], "CNY", "currency")
        check(all(r["currency"] == "CNY" for r in detail.values() if r["cost"]), "Per-image currency mismatch")
    bins = {r["bin"] for r in rows}
    check(bins == summary["by_bin"].keys(), "Bin keys differ")
    for group in bins:
        verify_group([r for r in rows if r["bin"] == group], summary["by_bin"][group], group)
    line = ("n={n}  MAE={mae:.6f}  RMSE={rmse:.6f}  "
            "Exact={exact_count}/{n} ({exact_accuracy:.2%})").format(**stats)
    same((out/"score.txt").read_text(encoding="utf-8").strip(), line, "score.txt")
    print(f"PASS | 30 images | {len(bins)} bins | {retries} retries | {line}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    try:
        verify(args.results, args.data)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
        parser.exit(1, f"FAIL | {exc}\n")
