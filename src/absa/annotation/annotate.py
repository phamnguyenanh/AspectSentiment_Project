"""Parallel LLM annotation pipeline for ABSA with batching and rate control."""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv

from absa.annotation.llm_client import (
    APIRequestError,
    AuthenticationError,
    OpenAICompatibleClient,
    RateLimitError,
)
from absa.annotation.prompt import ASPECTS, build_batch_prompt
from absa.utils.io import read_jsonl, write_jsonl_lines


VALID_LABELS = {"pos", "neu", "neg", "none"}

class OutputFormatError(RuntimeError):
    """Raised when the model output is not valid JSON for parsing."""


def check_auth_models(base_url: str, api_key: str, models: List[str]) -> Tuple[bool, str]:
    """Check authentication by calling a minimal chat completion on any model."""
    client = OpenAICompatibleClient(api_key=api_key, base_url=base_url)
    last_error = "no_models_available"
    for model in models:
        try:
            client.chat_completion(model=model, prompt="ping", max_tokens=1, timeout=30)
            return True, f"ok ({model})"
        except AuthenticationError as exc:
            last_error = f"auth ({model}): {exc}"
            continue
        except RateLimitError as exc:
            return True, f"rate_limited ({model})"
        except APIRequestError as exc:
            last_error = f"error ({model}): {exc}"
            continue
    return False, last_error

def parse_json_from_text(text: str) -> Optional[Any]:
    """Parse JSON object or array from a model response."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end == -1 or end <= start:
            start = text.find("{")
            end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None


def validate_absa_output(item: Dict[str, Any]) -> bool:
    """Validate the ABSA JSON output schema for a single item."""
    if "id" not in item:
        return False
    if set(item.keys()) != set(["id"] + ASPECTS):
        return False
    for aspect in ASPECTS:
        if item.get(aspect) not in VALID_LABELS:
            return False
    return True


def load_reviews(csv_path: str) -> List[Dict[str, Any]]:
    """Load reviews from a CSV file and assign IDs if missing."""
    df = pd.read_csv(csv_path)
    df.columns = [col.strip().lstrip("\ufeff") for col in df.columns]
    comment_col = None
    for col in ["comment", "review", "text", "content", "Comment"]:
        if col in df.columns:
            comment_col = col
            break
    if comment_col is None:
        raise ValueError("No comment column found in CSV.")
    if "id" not in df.columns:
        df = df.reset_index().rename(columns={"index": "id"})
    records = df[["id", comment_col]].rename(columns={comment_col: "comment"}).to_dict("records")
    return records


def build_batches(records: List[Dict[str, Any]], batch_size: int) -> List[List[Dict[str, Any]]]:
    """Split records into fixed-size batches."""
    return [records[i : i + batch_size] for i in range(0, len(records), batch_size)]


def annotate_batch(
    batch: List[Dict[str, Any]],
    client: OpenAICompatibleClient,
    model: str,
    max_retries: int,
    max_output_tokens: int,
) -> List[Dict[str, Any]]:
    """Annotate a batch of records with a single model."""
    prompt = build_batch_prompt(batch)
    last_error: Optional[str] = None
    for _ in range(max_retries):
        try:
            response = client.chat_completion(model=model, prompt=prompt, max_tokens=max_output_tokens)
            parsed = parse_json_from_text(response)
            if isinstance(parsed, dict):
                if len(batch) == 1:
                    if "id" not in parsed:
                        parsed["id"] = batch[0]["id"]
                    parsed = [parsed]
                else:
                    last_error = "Output is not a JSON array"
                    continue
            if not isinstance(parsed, list):
                last_error = "Output is not a JSON array"
                continue
            validated = []
            for item in parsed:
                if not isinstance(item, dict) or not validate_absa_output(item):
                    last_error = "Invalid JSON schema"
                    validated = []
                    break
                validated.append(item)
            if not validated:
                continue

            expected_ids = {str(r["id"]) for r in batch}
            parsed_ids = {str(item["id"]) for item in validated}
            if expected_ids != parsed_ids:
                last_error = "Missing or mismatched ids in output"
                continue

            output = []
            for record in batch:
                record_id = str(record["id"])
                item = next(i for i in validated if str(i["id"]) == record_id)
                result = {"id": record["id"], "comment": record["comment"]}
                for aspect in ASPECTS:
                    result[aspect] = item[aspect]
                output.append(result)
            return output
        except (AuthenticationError, RateLimitError):
            raise
        except (APIRequestError, Exception) as exc:  # noqa: BLE001
            last_error = str(exc)
    if last_error in {
        "Output is not a JSON array",
        "Invalid JSON schema",
        "Missing or mismatched ids in output",
    }:
        raise OutputFormatError(last_error)
    raise RuntimeError(last_error or "Annotation failed")


def process_records_with_model(
    records: List[Dict[str, Any]],
    client: OpenAICompatibleClient,
    model: str,
    batch_size: int,
    sleep_time: float,
    max_retries: int,
    max_output_tokens: int,
    output_jsonl: str,
    write_lock: threading.Lock,
    worker_name: str,
    processed_count: int,
    batch_index: int,
) -> Tuple[List[Dict[str, Any]], int, int, bool, bool, bool, bool]:
    """Process records using a single model and return failed records.

    Returns:
        remaining_records, processed_count, batch_index, rate_limited, processed_any, auth_failed, format_failed
    """
    retry_records: List[Dict[str, Any]] = []
    batches = build_batches(records, batch_size)
    processed_any = False

    for idx, batch in enumerate(batches, start=1):
        batch_index += 1
        try:
            results = annotate_batch(batch, client, model, max_retries, max_output_tokens)
            with write_lock:
                write_jsonl_lines(output_jsonl, results)
            processed_count += len(results)
            processed_any = True
            print(
                f"[{worker_name}] Model: {model} | Batch: {batch_index} | "
                f"Processed samples: {processed_count}"
            )
        except AuthenticationError as exc:
            print(f"[{worker_name}] Auth error: {exc} | Model: {model} | Batch: {batch_index}")
            remaining = batches[idx - 1 :]
            remaining_records = [item for sub in remaining for item in sub]
            return remaining_records, processed_count, batch_index, False, processed_any, True, False
        except RateLimitError as exc:
            print(f"[{worker_name}] Rate limit: {exc} | Model: {model} | Batch: {batch_index}")
            remaining = batches[idx - 1 :]
            remaining_records = [item for sub in remaining for item in sub]
            return remaining_records, processed_count, batch_index, True, processed_any, False, False
        except OutputFormatError as exc:
            print(
                f"[{worker_name}] Output format error: {exc} | Model: {model} | Batch: {batch_index}"
            )
            remaining = batches[idx - 1 :]
            remaining_records = [item for sub in remaining for item in sub]
            return remaining_records, processed_count, batch_index, False, processed_any, False, True
        except Exception as exc:  # noqa: BLE001
            print(f"[{worker_name}] Error: {exc} | Model: {model} | Batch: {batch_index}")
            retry_records.extend(batch)
        finally:
            time.sleep(sleep_time)

    return retry_records, processed_count, batch_index, False, processed_any, False, False


def fill_error_outputs(records: List[Dict[str, Any]], error: str) -> List[Dict[str, Any]]:
    """Create fallback outputs for failed records."""
    outputs = []
    for record in records:
        item = {"id": record["id"], "comment": record["comment"], "error": error}
        for aspect in ASPECTS:
            item[aspect] = "none"
        outputs.append(item)
    return outputs


def run_probe(
    input_csv: str,
    probe_output: str,
    model_priority: List[str],
    model_settings: Dict[str, Dict[str, Any]],
    max_retries: int,
    max_output_tokens: int,
    rate_limit_cooldown_sec: int,
    max_batch_size: int,
    base_url: str,
    probe_per_model: int,
    api_key: str,
) -> None:
    """Run a small probe batch for each model to validate availability."""
    records = load_reviews(input_csv)
    if not records:
        print("No records available for probing.")
        return
    sample = records[:probe_per_model]
    client = OpenAICompatibleClient(api_key=api_key, base_url=base_url)

    for model in model_priority:
        settings = model_settings.get(model)
        if settings is None:
            raise ValueError(f"Missing model settings for {model}")
        batch_size = min(int(settings["batch_size"]), max_batch_size)
        sleep_time = float(settings["sleep_time"])
        print(f"[Probe] Model: {model} | Samples: {len(sample)}")

        for batch in build_batches(sample, batch_size):
            try:
                results = annotate_batch(batch, client, model, max_retries, max_output_tokens)
                for item in results:
                    item["probe_model"] = model
                    item["probe_only"] = True
                write_jsonl_lines(probe_output, results)
                print(f"[Probe] Model: {model} | Batch size: {len(batch)} | ok")
            except AuthenticationError as exc:
                print(f"[Probe] Auth error: {exc} | Model: {model}")
                break
            except RateLimitError as exc:
                print(f"[Probe] Rate limit: {exc} | Model: {model}")
                break
            except Exception as exc:  # noqa: BLE001
                print(f"[Probe] Error: {exc} | Model: {model}")
                break
            finally:
                time.sleep(sleep_time)


def _worker(
    records: List[Dict[str, Any]],
    api_keys: List[str],
    base_url: str,
    model_priority: List[str],
    model_settings: Dict[str, Dict[str, Any]],
    max_retries: int,
    max_output_tokens: int,
    max_batch_size: int,
    rate_limit_cooldown_sec: int,
    output_jsonl: str,
    write_lock: threading.Lock,
    worker_name: str,
) -> None:
    processed_count = 0
    batch_index = 0
    key_index = 0
    model_cooldowns: Dict[str, float] = {}
    disabled_models: set[str] = set()

    while records and key_index < len(api_keys):
        client = OpenAICompatibleClient(api_key=api_keys[key_index], base_url=base_url)
        all_models_rate_limited = True

        for model in model_priority:
            if model in disabled_models:
                continue
            cooldown_until = model_cooldowns.get(model, 0.0)
            if cooldown_until > time.time():
                continue

            settings = model_settings.get(model)
            if settings is None:
                raise ValueError(f"Missing model settings for {model}")
            batch_size = int(settings["batch_size"])
            sleep_time = float(settings["sleep_time"])
            if batch_size > max_batch_size:
                batch_size = max_batch_size

            records, processed_count, batch_index, rate_limited, processed_any, auth_failed, format_failed = (
                process_records_with_model(
                    records=records,
                    client=client,
                    model=model,
                    batch_size=batch_size,
                    sleep_time=sleep_time,
                    max_retries=max_retries,
                    max_output_tokens=max_output_tokens,
                    output_jsonl=output_jsonl,
                    write_lock=write_lock,
                    worker_name=worker_name,
                    processed_count=processed_count,
                    batch_index=batch_index,
                )
            )

            if rate_limited:
                model_cooldowns[model] = time.time() + rate_limit_cooldown_sec

            if format_failed:
                disabled_models.add(model)
                all_models_rate_limited = False
                if not records:
                    break
                continue

            if processed_any or not rate_limited:
                all_models_rate_limited = False

            if auth_failed:
                continue

            if not records:
                break

        if records:
            if all_models_rate_limited and key_index + 1 < len(api_keys):
                print(f"[{worker_name}] Switching API key due to rate limits.")
                key_index += 1
                continue

            cooldown_waits = [t - time.time() for t in model_cooldowns.values() if t > time.time()]
            if cooldown_waits:
                sleep_for = min(cooldown_waits)
                print(f"[{worker_name}] All models cooling down. Sleeping {sleep_for:.1f}s")
                time.sleep(sleep_for)
                continue

            error_outputs = fill_error_outputs(records, error="All models failed")
            with write_lock:
                write_jsonl_lines(output_jsonl, error_outputs)
            break

def split_round_robin(records: List[Dict[str, Any]], num_workers: int) -> List[List[Dict[str, Any]]]:
    """Split records across workers in round-robin order."""
    splits = [[] for _ in range(num_workers)]
    for idx, record in enumerate(records):
        splits[idx % num_workers].append(record)
    return splits


def run_parallel_annotation(
    input_csv: str,
    output_jsonl: str,
    model_priority: List[str],
    model_settings: Dict[str, Dict[str, Any]],
    max_retries: int,
    max_output_tokens: int,
    rate_limit_cooldown_sec: int,
    max_batch_size: int,
    base_url: str,
    check_auth_first: bool = False,
    probe_per_model: int = 0,
    probe_output: str | None = None,
) -> None:
    """Run annotation with two parallel workers and resume capability."""
    load_dotenv()
    api_key_1 = (os.getenv("API_KEY_1") or "").strip()
    api_key_2 = (os.getenv("API_KEY_2") or "").strip()
    if not api_key_1 or not api_key_2:
        raise ValueError("API_KEY_1 and API_KEY_2 must be set in .env")

    if check_auth_first:
        ok_1, msg_1 = check_auth_models(base_url, api_key_1, model_priority)
        ok_2, msg_2 = check_auth_models(base_url, api_key_2, model_priority)
        print(f"[Auth] API_KEY_1: {'ok' if ok_1 else msg_1}")
        print(f"[Auth] API_KEY_2: {'ok' if ok_2 else msg_2}")
        if not ok_1 or not ok_2:
            raise ValueError("Authentication check failed. Verify API keys and base URL.")

    if probe_per_model > 0:
        output_path = probe_output or "data/annotated/probe_absa_labels.jsonl"
        run_probe(
            input_csv=input_csv,
            probe_output=output_path,
            model_priority=model_priority,
            model_settings=model_settings,
            max_retries=max_retries,
            max_output_tokens=max_output_tokens,
            rate_limit_cooldown_sec=rate_limit_cooldown_sec,
            max_batch_size=max_batch_size,
            base_url=base_url,
            probe_per_model=probe_per_model,
            api_key=api_key_1,
        )
        print(f"Probe results saved to {output_path}")
        return

    all_records = load_reviews(input_csv)
    existing = read_jsonl(output_jsonl)
    processed_ids = {str(item.get("id")) for item in existing}
    pending = [record for record in all_records if str(record.get("id")) not in processed_ids]

    if not pending:
        print("No new records to annotate.")
        return

    worker_records = split_round_robin(pending, num_workers=2)
    write_lock = threading.Lock()

    workers = [
        threading.Thread(
            target=_worker,
            kwargs={
                "records": worker_records[0],
                "api_keys": [api_key_1, api_key_2],
                "base_url": base_url,
                "model_priority": model_priority,
                "model_settings": model_settings,
                "max_retries": max_retries,
                "max_output_tokens": max_output_tokens,
                "max_batch_size": max_batch_size,
                "rate_limit_cooldown_sec": rate_limit_cooldown_sec,
                "output_jsonl": output_jsonl,
                "write_lock": write_lock,
                "worker_name": "Worker A",
            },
            daemon=True,
        ),
        threading.Thread(
            target=_worker,
            kwargs={
                "records": worker_records[1],
                "api_keys": [api_key_2, api_key_1],
                "base_url": base_url,
                "model_priority": model_priority,
                "model_settings": model_settings,
                "max_retries": max_retries,
                "max_output_tokens": max_output_tokens,
                "max_batch_size": max_batch_size,
                "rate_limit_cooldown_sec": rate_limit_cooldown_sec,
                "output_jsonl": output_jsonl,
                "write_lock": write_lock,
                "worker_name": "Worker B",
            },
            daemon=True,
        ),
    ]

    for worker in workers:
        worker.start()

    for worker in workers:
        worker.join()


if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Run ABSA LLM annotation.")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config file")
    parser.add_argument("--input", help="Override input CSV path")
    parser.add_argument("--output", help="Override output JSONL path")
    parser.add_argument(
        "--check-auth",
        action="store_true",
        help="Verify API keys against the models endpoint before annotation",
    )
    parser.add_argument(
        "--probe-per-model",
        type=int,
        default=0,
        help="Run a small probe batch per model and exit",
    )
    parser.add_argument(
        "--probe-output",
        help="Output JSONL for probe results",
    )
    args = parser.parse_args()

    load_dotenv()

    with open(args.config, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    input_csv = args.input or cfg["dataset"]["processed_data_path"]
    output_jsonl = args.output or cfg["dataset"]["annotated_data_path"]
    base_url = (os.getenv("OPENAI_BASE_URL") or "https://api.groq.com/openai/v1").strip()

    run_parallel_annotation(
        input_csv=input_csv,
        output_jsonl=output_jsonl,
        model_priority=cfg["annotation"]["model_priority"],
        model_settings=cfg["annotation"]["model_settings"],
        max_retries=int(cfg["annotation"]["max_retries"]),
        max_output_tokens=int(cfg["annotation"]["max_output_tokens"]),
        rate_limit_cooldown_sec=int(cfg["annotation"]["rate_limit_cooldown_sec"]),
        max_batch_size=int(cfg["annotation"]["max_batch_size"]),
        base_url=base_url,
        check_auth_first=args.check_auth,
        probe_per_model=args.probe_per_model,
        probe_output=args.probe_output,
    )

























