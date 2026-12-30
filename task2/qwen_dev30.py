"""FSC-147 Dev30: one isolated vision request per raw JPEG, with resumable logs."""
import argparse
import base64
import csv
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
PARAMS = {"model": "qwen3.8-flash", "enable_thinking": False, "temperature": 0, "max_tokens": 64}
PROMPT = ('Count the visible instances of the category "{label}" in this image. '
          'Count each instance once. Return only a non-negative integer.')
FIELDS = "id,pred,latency_ms,input_tokens,output_tokens,cost,status".split(",")


def get_key(env):
    # Never execute or export arbitrary assignments from an .env file.
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if env.is_file():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            m = re.fullmatch(r"\s*(?:export\s+)?DASHSCOPE_API_KEY\s*=\s*([^#]+?)(?:\s*#.*)?", line)
            if m:
                key = m.group(1).strip().strip("\"'").strip()
    if not key or len(key) < 16 or not key.isascii() or any(ch.isspace() for ch in key):
        raise ValueError("Set a valid DASHSCOPE_API_KEY in the environment or the specified .env file.")
    return key


def samples(folder):
    with (folder / "dev30.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 30 or len({x["id"] for x in rows}) != 30:
        raise ValueError("Expected 30 unique samples")
    with (folder / "dev30_predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        template = csv.DictReader(f)
        if template.fieldnames != FIELDS or [r["id"] for r in template] != [r["id"] for r in rows]:
            raise ValueError("Template/manifest mismatch")
    for row in rows:
        if not re.fullmatch(r"[0-9]+", row["id"]) or row["image"] != f"images/{row['id']}.jpg":
            raise ValueError("Invalid manifest path")
        jpeg = (folder / row["image"]).read_bytes()
        if hashlib.sha256(jpeg).hexdigest() != row["sha256"]:
            raise ValueError(f"Image mismatch: {row['id']}")
        row["jpeg"] = jpeg
    return rows


def request_body(jpeg, label):
    image = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    return {**PARAMS, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": image}},
        {"type": "text", "text": PROMPT.format(label=label)},
    ]}]}


def estimate_cny(usage):
    # Beijing online inference, CNY per million tokens. Estimates exclude free quotas.
    n, m = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if n is None or m is None:
        return None
    hit = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return round((0.8 * (n - hit) + 0.1 * hit + 2.7 * m) / 1_000_000, 8)


def infer(row, key):
    body = request_body(row["jpeg"], row["label"])
    log = {"started_utc": datetime.now(timezone.utc).isoformat(), "status": "failed"}
    start = time.perf_counter()
    try:
        response = requests.post(URL, headers={"Authorization": f"Bearer {key}"},
                                 json=body, allow_redirects=False, timeout=(15, 300))
        log.update(latency_ms=round((time.perf_counter()-start)*1000), http=response.status_code)
        if response.status_code != 200:
            log["error"] = "HTTP " + str(response.status_code)
            try:
                error = response.json().get("error", {})
                code = error.get("type", error.get("code", ""))
                if re.fullmatch(r"[A-Za-z_0-9.-]{1,64}", str(code)):
                    log["error_type"] = str(code)
                if re.fullmatch(r"[A-Za-z_0-9.-]{1,64}", str(error.get("code",""))):
                    log["code"] = error["code"]
            except (ValueError, AttributeError):
                pass
            return log
        data = response.json()
        choice = data["choices"][0]
        answer = choice["message"]["content"]
        # Keep only the actual answer and accounting data, never the reasoning.
        usage = data.get("usage") or {}
        log.update(response_model=data.get("model"), finish_reason=choice["finish_reason"],
                   answer=answer, usage=usage, estimated_cny=estimate_cny(usage))
        if log["response_model"] != PARAMS["model"] and not re.fullmatch(r"qwen3[.]8-flash-[0-9-]+", log["response_model"] or ""):
            log["error"] = "unexpected model"
        elif log["finish_reason"] != "stop":
            log["error"] = "incomplete reply"
        elif not isinstance(answer, str) or not re.fullmatch(r"[0-9]+", answer.strip()):
            log["error"] = "expected one nonnegative integer"
        else:
            log.update(status="ok", pred=int(answer.strip()))
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        log.update(error=type(exc).__name__, latency_ms=round((time.perf_counter()-start)*1000))
    return log


def write_json(dest, value):
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(dest)


def export(rows, runs, out):
    tmp = out/"predictions.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for row in rows:
            key = row["id"]
            attempts = runs[key]["attempts"]
            if not attempts:
                writer.writerow({"id": key})
                continue
            a = attempts[-1]
            usage = a.get("usage", {})
            cost = a.get("estimated_cny")
            writer.writerow(dict(id=key, pred=a.get("pred"), status=a["status"],
                            latency_ms=a.get("latency_ms"), input_tokens=usage.get("prompt_tokens"),
                            output_tokens=usage.get("completion_tokens"),
                            cost=f"{cost:.8f}" if cost is not None else ""))
    tmp.replace(out/"dev30_predictions.csv")


def execute(args):
    rows = samples(args.input)
    print("30/30 verified ·", PARAMS["model"], "·", "thinking off", flush=True)
    out = args.out
    logs = out/"responses"
    runs = {}
    for r in rows:
        k = r["id"]
        p = logs/f"{k}.json"
        config = {n: r[n] for n in ("id","label","sha256")}
        config.update(endpoint=URL, parameters=PARAMS, prompt=PROMPT.format(label=r["label"]))
        run = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {**config, "attempts":[]}
        if any(run.get(name) != val for name, val in config.items()):
            raise ValueError(f"Incompatible cached run for {k}. Use a different output directory.")
        runs[k] = run
    def complete(run):
        return bool(run["attempts"]) and run["attempts"][-1]["status"] == "ok"
    def total():
        return sum(complete(run) for run in runs.values())
    print(f"{total()}/30 previously completed", flush=True)
    if not args.run or total()==30:
        if total()==30:
            export(rows, runs, out)
        return
    key = get_key(args.env)
    logs.mkdir(exist_ok=True, parents=True)
    write_json(out/"config.json", dict(endpoint=URL, parameters=PARAMS, prompt=PROMPT,
        input_sha256=hashlib.sha256((args.input/"dev30.csv").read_bytes()).hexdigest(),
        cost="Estimated CNY using official prices for the final attempt, not actual billed amount",
        token_rates_cny_per_million={"input":0.8, "cache_hit":0.1, "output":2.7},
        status="Only status ok is scored. Each successful prediction is frozen."))
    sent = 0
    export(rows, runs, out)
    for row in rows:
        k = row["id"]
        run = runs[k]
        if complete(run) or (run["attempts"] and not args.retry_failed):
            continue
        if sent >= args.limit:
            break
        path = logs/f"{k}.json"
        run["attempts"].append({"status":"interrupted"})
        write_json(path, run)
        result = infer(row, key)
        sent += 1
        run["attempts"][-1] = result
        write_json(path, run)
        export(rows, runs, out)
        print(f"{total():2}/30  id={k}  {result['status']}  {result.get('latency_ms')}ms",
              result.get("error",""), result.get("error_type",""), flush=True)
        if result.get("http") != 200 or result.get("error") == "unexpected model" or (sent == 1 and result["status"] != "ok"):
            break
    print(f"Valid {total()}/30 · new requests {sent}")
    if total() < 30 and (sent < args.limit or args.limit == 30):
        raise SystemExit(2)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=Path("data/dev30/input"))
    cli.add_argument("--out", type=Path, default=Path("results/task2/dev30_qwen"))
    cli.add_argument("--env", type=Path, default=Path(".env"))
    cli.add_argument("--run", action="store_true", help="Send billable requests. Without this, only validate.")
    cli.add_argument("--retry-failed", action="store_true", help="Allow one more attempt for failed records.")
    cli.add_argument("--limit", type=int, default=30)
    try:
        execute(cli.parse_args())
    except (OSError, ValueError) as exc:
        cli.exit(1, f"{exc}\n")
