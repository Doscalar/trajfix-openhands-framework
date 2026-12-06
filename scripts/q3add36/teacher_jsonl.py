"""Prepare native OpenHands exports for Qwen SFT, counting individual trajectory occurrences."""
import bisect
import fcntl
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import tokenizers
import transformers
from transformers import AutoTokenizer
from transformers.utils.chat_template_utils import render_jinja_template

from common500 import ROOT, atomic, digest, read, sha
from protocol import CAP, MODEL
from sft_manifest import ARMS, CLASSES, FORMAT, paper_index, project_path, sample_id, statistics

DEST = ROOT / "results/qwen3_8b_openhands"
HEADER = "<|im_start|>assistant\n"
END = "<|im_end|>\n"


class Encoder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        if not tokenizer.is_fast:
            raise ValueError("Assistant loss masking requires the fast Qwen tokenizer")
        template = tokenizer.get_chat_template()
        a = '{%- elif message.role == "assistant" %}'
        t = '{%- elif message.role == "tool" %}'
        if template.count(a) != 1 or template.count(t) != 1 or template.index(a) >= template.index(t):
            raise ValueError("Unrecognized Qwen3 template: verify its assistant boundaries before preparing data")
        # Generation tags record character offsets and emit no text. Literal ChatML in a
        # command, tool schema, or observation therefore cannot create a supervised turn.
        self.marked = template.replace(a, a + "{%- generation %}").replace(t, "{%- endgeneration %}" + t)

    def encode(self, messages, tools):
        texts, spans = render_jinja_template(conversations=[messages], tools=tools, chat_template=self.marked,
                                            return_assistant_tokens_mask=True, add_generation_prompt=False,
                                            enable_thinking=True, **self.tokenizer.special_tokens_map)
        text, turns = texts[0], spans[0]
        if not turns or len(turns) != sum(m["role"] == "assistant" for m in messages):
            raise ValueError("Missing a supervised assistant turn")
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                 truncation=False, verbose=False)
        ids = encoded["input_ids"]
        starts = [offset[0] for offset in encoded["offset_mapping"]]
        labels = []
        for a, b in turns:
            if not text.startswith(HEADER, a) or not text.startswith(END, b - len(END)):
                raise ValueError("Qwen chat-template boundaries changed")
            first = bisect.bisect_left(starts, a + len(HEADER))
            stop = bisect.bisect_left(starts, b - 1)
            if first < 1 or first >= stop or ids[stop - 1] != self.tokenizer.eos_token_id:
                raise ValueError("Invalid assistant mask at the genuine end of turn")
            labels.extend(range(first, stop))
        return ids, labels


def windows(ids, targets, cap):
    """Keep each supervised position once. Overlap supplies prior context, never duplicate loss."""
    if cap < 2:
        raise ValueError("Training context must allow a causal predecessor")
    i = 0
    while i < len(targets):
        first = targets[i]
        start = 0 if i == 0 and first < cap else max(0, first - cap // 2)
        end = min(start + cap, len(ids))
        j = bisect.bisect_left(targets, end, i)
        yield start, ids[start:end], [p - start for p in targets[i:j]]
        i = j


def conversation(record):
    messages, tools = record["messages"], record["tools"]
    if not isinstance(messages, list) or not messages or not isinstance(tools, list) or not tools:
        raise ValueError("Expected public messages and native tool schemas")
    names = {t["function"]["name"] for t in tools}
    pending = {}
    for m in messages:
        role = m["role"]
        if role not in ("system", "user", "assistant", "tool") or not isinstance(m["content"], str):
            raise ValueError("Invalid public message")
        if role == "tool":
            if m.get("tool_call_id") not in pending:
                raise ValueError("Tool observation does not match a pending call")
            del pending[m["tool_call_id"]]
        elif pending:
            raise ValueError("Missing tool observation before the next decision")
        if role == "assistant":
            calls = m.get("tool_calls", [])
            for call in calls:
                fn = call["function"]
                if fn["name"] not in names or not isinstance(fn["arguments"], (dict, str)) or call["id"] in pending:
                    raise ValueError("Invalid native function call")
                pending[call["id"]] = fn["name"]
    submitted = list(pending.values()) == ["finish"]
    if (pending and not submitted) or (record["stop"] == "finish") != submitted:
        raise ValueError("Terminal tool action disagrees with the recorded stop")
    return messages, tools


def tokenize_row(encoder, messages, tools, cap, temp, final, storage_key):
    ids, positions = encoder.encode(messages, tools)
    chunks = []
    for number, (start, part, mask) in enumerate(windows(ids, positions, cap)):
        relative = Path("tokens") / storage_key[:2] / f"{storage_key}.{number}.npz"
        out = temp / relative
        out.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(out, ids=np.asarray(part, dtype=np.int32), pos=np.asarray(mask, dtype=np.int32))
        chunks.append({"path": str((final / relative).relative_to(ROOT)), "start": start,
                       "tokens": len(part), "targets": len(mask), "sha256": sha(out)})
    return {"chunks": chunks, "full_tokens": len(ids), "targets": len(positions)}


def prepare(export, output_root=DEST):
    source = project_path(export)
    parent = project_path(output_root)
    files = {k: project_path(source / (k + ".jsonl")) for k in CLASSES}
    source_hashes = {k: sha(p) for k, p in files.items()}
    meta = project_path(source / "summary.json")
    declared = read(meta)["counts"] if meta.is_file() else None
    if declared is not None and set(declared) != set(CLASSES):
        raise ValueError("Export summary does not describe all four classes")
    tok_files = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json")
    identity = {"format": FORMAT, "input_sha256": source_hashes, "context": CAP,
                "tokenizer_sha256": {k: sha(MODEL / k) for k in tok_files if (MODEL / k).is_file()},
                "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
                "preprocessor_sha256": sha(Path(__file__)), "indexer_sha256": sha(Path(__file__).with_name("sft_manifest.py"))}
    snapshot = digest(identity)
    final = project_path(parent / snapshot / "data")
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / (snapshot + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = final / "train.json"
        if result.exists():
            prior = read(result)
            if prior["input_identity"] != identity or (declared is not None and declared != prior["source_counts"]):
                raise ValueError("Cached manifest and export disagree")
            return result
        encoder = Encoder(AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True))
        with tempfile.TemporaryDirectory(prefix=".preparing-", dir=parent) as directory:
            dest = Path(directory) / "data"
            dest.mkdir()
            rows, encoded = {}, {}
            counts = Counter({k: 0 for k in CLASSES})
            for group, file in files.items():
                actual = hashlib.sha256()
                with file.open("rb") as stream:
                    for line_number, line in enumerate(stream, 1):
                        actual.update(line)
                        try:
                            row = json.loads(line)
                            issue, trace = row["instance_id"], row["trajectory_id"]
                            partner = row["paired_recovery"]
                            key = sample_id(issue, group, trace, partner)
                            if key in rows:
                                raise ValueError(f"Duplicate trajectory occurrence {key}")
                            messages, tools = conversation(row)
                            public = [messages, tools]
                            # Rendering preserves dict insertion order. Compare original failures semantically,
                            # but reuse physical tokens only if the ordered rendering inputs are identical.
                            wire = json.dumps(public, ensure_ascii=True, separators=(",", ":")).encode()
                            storage = hashlib.sha256(wire).hexdigest()
                            if storage not in encoded:
                                encoded[storage] = tokenize_row(encoder, messages, tools, CAP, dest, final, storage)
                            rows[key] = {**encoded[storage], "instance_id": issue, "class": group,
                                         "trajectory_id": trace, "paired_recovery": partner,
                                         "initial_failure_id": row["initial_failure_id"], "stop": row["stop"],
                                         "conversation_sha256": digest(public), "source_line": line_number}
                            counts[group] += 1
                        except (KeyError, TypeError, ValueError) as exc:
                            raise ValueError(f"{file.name}:{line_number}: {exc}") from exc
                if actual.hexdigest() != source_hashes[group]:
                    raise ValueError(f"{file.name} changed during preparation")
            classes, groups, pairs = paper_index(rows)
            if declared is not None and declared != dict(counts):
                raise ValueError("JSONL counts disagree with the export summary")
            data = {"format": FORMAT, "context": CAP, "input_identity": identity,
                    "export": str(source.relative_to(ROOT)), "source_counts": dict(counts),
                    "classes": classes, "groups": groups, "pairs": pairs, "rows": rows,
                    "stats": {arm: statistics(rows, groups[arm]) for arm in ARMS},
                    "loss": "assistant body and end of turn only; overlapping context has zero repeated targets"}
            atomic(dest / "train.json", data)
            final.parent.mkdir(exist_ok=True, parents=True)
            dest.rename(final)
    return result
