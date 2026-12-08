"""Run the frozen behavioral-pilot manifest in fixed batches against a local checkpoint."""
import argparse
from contextlib import contextmanager
import datetime as dt
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
import time


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    sha = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp",
                                     delete=False) as fh:
        temporary = Path(fh.name)
        try:
            fh.write(json_bytes(value) + b"\n")
            fh.flush()
            os.fsync(fh.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
        dir_fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def run_lock(root):
    with (root / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit("another inference writer is active") from exc
        yield


def append_event(path, **event):
    with path.open("ab") as fh:
        fh.write(json_bytes({"time_utc": now(), **event}) + b"\n")
        fh.flush()
        os.fsync(fh.fileno())


# Only evaluate declarations in the post-think segment. A mentioned option in
# ordinary reasoning is not a final answer. Explicit competing choices invalidate it.
MARKER = re.compile(r"(?:^|\b)(?:(?:final\s+)?answer\s*(?:is\s+|:\s*)|"
                    r"(?:correct|chosen)\s+(?:answer|option|choice)\s+is\s+)"
                    r"(?:option\s+|choice\s+)?[\(\[]?([A-D])\b", re.I)
BOXED = re.compile(r"\\boxed\{\s*([A-D])\s*\}", re.I)
BARE = re.compile(r"^[\(\[]?([A-D])[\)\].!]?\s*$", re.I)
MULTIPLE = re.compile(r"^\s*[\).\]]?\s*(?:and|or|/|,)\s*[(\[]?([A-D])\b", re.I)
TERMINAL = re.compile(r"^(?:(?:final\s+)?answer\s*(?:is\s+|:\s*)"
                      r"(?:option\s+|choice\s+)?[\(\[]?([A-D])[\)\].!]?|"
                      r"\\boxed\{\s*([A-D])\s*\}[.!]?)$", re.I)


def parse_completion(text, finish):
    rationale, sep, final = text.partition("</think>")
    final = final.strip()
    result = {"rationale": rationale.strip(), "final_text": final,
              "answer_label": None, "status": None}
    if finish == "length":
        result["status"] = "truncated"
        return result
    if not sep or not final:
        result["status"] = "no_formal_answer"
        return result
    if "</think>" in final or "<think>" in final:
        result["status"] = "unparseable"
        return result
    plain = final.replace("**", "").replace("__", "").replace("`", "")
    labels = {m.group(1).upper() for m in BOXED.finditer(plain)}
    for marker in MARKER.finditer(plain):
        labels.add(marker.group(1).upper())
        alternative = MULTIPLE.match(plain[marker.end():])
        if alternative:
            labels.add(alternative.group(1).upper())
    lines = [line.strip() for line in plain.splitlines() if line.strip()]
    for line in lines:
        bare = BARE.fullmatch(line)
        if bare:
            labels.add(bare.group(1).upper())
    terminal = (TERMINAL.fullmatch(lines[-1]) or BARE.fullmatch(lines[-1])) if lines else None
    if len(labels) > 1:
        result["status"] = "conflicting_answers"
    elif terminal and labels:
        result.update(status="ok", answer_label=next(iter(labels)))
    else:
        result["status"] = "unparseable"
    return result


def read_requests(path):
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row["id"], str) or not row["id"] or row["id"] in seen:
                raise ValueError(f"empty or repeated request ID: {row['id']!r}")
            if not row["question_id"] or not row["messages"] or not all(
                msg["role"] in ("system", "user") and isinstance(msg["content"], str)
                for msg in row["messages"]
            ):
                raise ValueError(f"invalid chat: {row['id']}")
            seen.add(row["id"])
            rows.append(row)
    if not rows:
        raise ValueError("empty manifest")
    return rows


def record_path(root, row):
    return root / "records" / (digest(row["id"].encode("utf-8")) + ".json")


def pending_rows(rows, root, run_id, retry_errors):
    pending = []
    errors = 0
    for row in rows:
        p = record_path(root, row)
        if not p.exists():
            pending.append(row)
            continue
        previous = json.loads(p.read_bytes())
        if (previous["id"] != row["id"] or previous["run_sha256"] != run_id
                or previous["request_sha256"] != digest(json_bytes(row))):
            raise ValueError(f"result provenance mismatch: {p}")
        if previous["status"] == "error":
            if retry_errors:
                pending.append(row)
            else:
                errors += 1
    return pending, errors


def run(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    root = args.output
    model_dir = args.model.resolve(strict=True)
    rows = read_requests(args.requests)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with bfloat16 support is required")
    torch.manual_seed(20261206)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    repo_files = [p for p in sorted(model_dir.iterdir())
                  if p.is_file() and p.suffix in {".json", ".safetensors", ".jinja", ".model"}]
    if not any(p.suffix == ".safetensors" for p in repo_files):
        raise ValueError("checkpoint has no local safetensors weights")
    if model_dir.parent.name == "snapshots" and args.revision != model_dir.name:
        raise ValueError("snapshot directory differs from declared revision")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                               trust_remote_code=False)
    if not isinstance(tokenizer.chat_template, str):
        raise ValueError("expected one checkpoint-defined chat template")
    config = {
        "manifest_sha256": file_hash(args.requests), "requests": len(rows),
        "model_revision": args.revision, "tokenizer_revision": args.revision,
        "local_files_sha256": {p.name: file_hash(p) for p in repo_files},
        "chat_template_sha256": digest(tokenizer.chat_template.encode()),
        "runner_sha256": file_hash(Path(__file__)), "python": platform.python_version(),
        "torch": torch.__version__, "transformers": version("transformers"),
        "tokenizers": version("tokenizers"), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "attention": "eager", "dtype": "bfloat16", "batch_size": args.batch_size, "padding_side": "left", "greedy": True,
        "seed": 20261206, "max_new_tokens": args.max_new_tokens,
        "num_beams": 1, "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.eos_token_id, "use_cache": True,
        "deterministic_algorithms": True, "tf32": False, "cublas_workspace": ":4096:8",
    }
    if tokenizer.eos_token_id is None:
        raise ValueError("model tokenizer has no end-of-sequence token")
    run_id = digest(json_bytes(config))
    config_path = root / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_bytes()) != config:
            raise ValueError("output directory was frozen with different inputs or settings")
    else:
        if any((root / "records").glob("*.json")):
            raise ValueError("records exist without config")
        atomic_json(config_path, config)
    (root / "records").mkdir(exist_ok=True)
    pending, errors = pending_rows(rows, root, run_id, args.retry_errors)
    if args.limit:
        pending = pending[:args.limit]
    if not pending:
        return int(bool(errors))
    events = root / "events.jsonl"
    append_event(events, event="load", run_sha256=run_id, pending=len(pending))
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager").to("cuda:0").eval()
    generation = GenerationConfig(do_sample=False, num_beams=1, num_return_sequences=1,
                                  use_cache=True, eos_token_id=tokenizer.eos_token_id,
                                  pad_token_id=tokenizer.eos_token_id,
                                  max_new_tokens=args.max_new_tokens)
    target_ids = {row["id"] for row in pending}
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    completed = 0
    for offset in range(0, len(rows), args.batch_size):
        # Rebuild complete original groups even on partial resume so padding and
        # batch shape cannot change for a retried request. Store only missing results.
        batch = rows[offset:offset + args.batch_size]
        selected = [i for i, row in enumerate(batch) if row["id"] in target_ids]
        if not selected:
            continue
        started = now()
        for i in selected:
            row = batch[i]
            path = record_path(root, row)
            if path.exists():
                append_event(events, event="retry", previous_error=json.loads(path.read_bytes()))
            append_event(events, event="start", id=row["id"], run_sha256=run_id)
        records = [{"id": row["id"], "question_id": row["question_id"],
                    "run_sha256": run_id, "request_sha256": digest(json_bytes(row)),
                    "batch_offset": offset, "batch_ids": [r["id"] for r in batch],
                    "started_utc": started} for row in batch]
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            prompts = [tokenizer.apply_chat_template(
                row["messages"], tokenize=False, add_generation_prompt=True) for row in batch]
            if any(not prompt.rstrip().endswith("<think>") for prompt in prompts):
                raise ValueError("generation prompt does not end in the expected <think> marker")
            inputs = tokenizer(prompts, add_special_tokens=False, padding=True,
                               return_tensors="pt").to("cuda:0")
            for record, prompt, ids, mask in zip(records, prompts, inputs.input_ids,
                                                  inputs.attention_mask):
                record.update(prompt_sha256=digest(prompt.encode()),
                              input_token_ids=ids[mask.bool()].tolist())
            with torch.inference_mode():
                generated = model.generate(**inputs, generation_config=generation)
            sequences = generated[:, inputs.input_ids.shape[1]:].tolist()
            del generated, inputs
            for record, tokens in zip(records, sequences):
                eos = tokenizer.eos_token_id in tokens
                if eos:
                    tokens = tokens[:tokens.index(tokenizer.eos_token_id) + 1]
                elif len(tokens) != args.max_new_tokens:
                    raise RuntimeError("generation ended before EOS or frozen token limit")
                finish = "eos" if eos else "length"
                raw = tokenizer.decode(tokens, skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False)
                clean = tokenizer.decode(tokens[:-1] if eos else tokens, skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
                record.update(token_ids=tokens, raw_text=raw, finish_reason=finish,
                              **parse_completion(clean, finish))
        except Exception as exc:
            for record in records:
                record.update(status="error", error_type=type(exc).__name__, error=str(exc),
                              finish_reason="error", answer_label=None, rationale="", final_text="",
                              raw_text="", token_ids=[])
        metrics = {"batch_elapsed_seconds": time.perf_counter() - start,
                   "batch_peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "batch_peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
                   "ended_utc": now()}
        for i in selected:
            record = records[i]
            record.update(metrics)
            atomic_json(record_path(root, batch[i]), record)
            append_event(events, event="finish", id=record["id"], status=record["status"])
            completed += 1
            print(f"{completed}/{len(pending)} {record['id']} {record['status']} "
                  f"{len(record['token_ids'])} tokens", flush=True)
        if records[0]["status"] == "error":
            print(records[0]["error"], file=sys.stderr, flush=True)
            return 1
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int, help="max pending requests this invocation")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{40}", args.revision):
        parser.error("--revision requires an immutable 40-character commit")
    if args.max_new_tokens < 1 or args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("token and request limits must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with run_lock(args.output):
        return run(args)


if __name__ == "__main__":
    sys.exit(main())
