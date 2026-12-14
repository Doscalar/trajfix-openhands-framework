"""Versioned, private replay evidence and content-addressed code checkpoints."""
import copy
import hashlib
import os
import re
import sys
import tempfile
from functools import lru_cache
from importlib import metadata
from pathlib import Path

from task import ROOT, digest
from layer_evidence import fingerprint

FORMAT = "openhands-state-v2"
OBJECTS = ROOT / "data/openhands_replay/patches"
MAX_PATCH = 64 * 1024 * 1024


def _bytes(text):
    return text.encode("utf8", "surrogateescape")


def object_path(checksum):
    if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("Invalid checkpoint digest")
    path = OBJECTS / checksum[:2] / (checksum + ".patch")
    if path.resolve() != path:
        raise ValueError("Unexpected checkpoint path")
    return path


def save_patch(text):
    data = _bytes(text)
    checksum = hashlib.sha256(data).hexdigest()
    result = {"sha256": checksum, "size": len(data), "available": len(data) <= MAX_PATCH}
    if not result["available"]:
        return result
    path = object_path(checksum)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as fp:
            temp = Path(fp.name)
            fp.write(data)
        try:
            try:
                os.link(temp,path)
            except FileExistsError:
                pass
        finally:
            temp.unlink(missing_ok=True)
    if path.stat().st_size != len(data) or hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError("Checkpoint object differs from its content address")
    return result


def read_patch(ref):
    if not ref["available"]:
        raise ValueError("Patch exceeds the configured archive limit")
    data = object_path(ref["sha256"]).read_bytes()
    if len(data) != ref["size"] or hashlib.sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError("Broken checkpoint object")
    return data.decode("utf8","surrogateescape")


@lru_cache(maxsize=1)
def driver_versions():
    values={"python":tuple(sys.version_info[:3])}
    for package in ("openhands-ai","openhands-aci","litellm"):
        try:values[package]=metadata.version(package)
        except metadata.PackageNotFoundError:values[package]=None
    # Use JSON types on both sides of a persisted trace.
    values["python"]=list(values["python"])
    return values


def task_key(task):
    return {"task_digest":task.identity,"repo":task.repo,"head":task.head,"workdir":task.workdir,
            "image":task.v21["image_name"] if task.v21 else task.identity}


def row_identity(row):
    public={"action":digest(row["action"]),"observation":digest(row["observation"]),
            "tool_output":digest(row.get("tool_output")),"tree":row["tree"]}
    if "batch_start" in row:
        public["batch_start"]=row["batch_start"]
    return public


def state_is_observed(state):
    if not isinstance(state,dict) or not state.get("temp",{}).get("complete"):
        return "temporary_state_unobserved"
    if not state.get("writable_layer",{}).get("complete"):
        return "writable_layer_unobserved"
    if not {"shell","allocations","live_processes","allocation_error","git_index"}.issubset(state):
        return "state_evidence_missing"
    if state.get("unscoped_python"):
        return "unscoped_numerical_process"
    if state.get("unobserved_stream"):
        return "clipped_stream_unobserved"
    if state.get("allocation_error"):
        return "allocation_event_error"
    if state.get("live_processes") or state.get("shell",{}).get("quiescent") is False:
        return "live_or_unobserved_session"
    return None


def state_difference(expected, actual):
    for state in (expected, actual):
        issue = state_is_observed(state)
        if issue:return issue
    prior, live = expected.get("terminal_stream") or {}, actual.get("terminal_stream") or {}
    if (prior.get("clipped") or live.get("clipped")) and prior != live:
        return "clipped_stream_changed"
    if expected.get("python_seed_calls") != actual.get("python_seed_calls"):return "numerical_invocations_changed"
    if expected["allocations"] != actual["allocations"]:return "allocation_events_changed"
    if expected["temp"]["sha256"] != actual["temp"]["sha256"]:return "temporary_contents_changed"
    if expected["git_index"] != actual["git_index"]:return "staged_index_changed"
    if expected["writable_layer"]["sha256"] != actual["writable_layer"]["sha256"]:return "writable_layer_changed"
    if expected["shell"] != actual["shell"]:return "shell_state_changed"
    return None


class Recorder:
    def __init__(self, task, box, header, tools):
        self.box = box
        self.identity = {**task_key(task),"runtime_config":digest({k:(task.image_config or {}).get(k) for k in ("entrypoint","image_env","image_user")}),
                         "driver":driver_versions(),"tools":digest(tools),"header":digest(header),
                         "resources":digest(box.replay_resources),"initial_tree":box.initial_tree,
                         "initial_state":box.initial_replay_state}
        self.start=digest([FORMAT,self.identity])
        self.records=[]
        self.tree=box.initial_tree
        self.patch=save_patch("")
    def add(self,row,status,state):
        if state is None:raise RuntimeError("Instrumented actor omitted its state receipt")
        if row["tree"]!=self.tree:
            exported=self.box.call("export")
            if exported.get("tree")!=row["tree"]:raise RuntimeError("Repository changed while saving the code checkpoint")
            self.patch=save_patch(exported["patch"]);self.tree=row["tree"]
        if row.get("tool_output") and "\n[... output clipped ...]\n" in row["tool_output"] and state.get("terminal_stream") is None:
            state={**state,"unobserved_stream":True}
        data={"public":row_identity(row),"notices":[],"status":dict(status),"state":state,"patch":dict(self.patch)}
        prev=self.records[-1]["link"] if self.records else self.start
        self.records.append({**data,"link":digest([prev,data])})
    def _seal_last(self):
        record = self.records[-1]
        prev = self.records[-2]["link"] if len(self.records) > 1 else self.start
        record["link"] = digest([prev, {k:v for k,v in record.items() if k != "link"}])

    def adopt(self, row):
        # Keep the current sandbox's measured state. Only the equivalent displayed observation is adopted.
        record = self.records[-1]
        public = row_identity(row)
        if public != record["public"]:
            record["live_public"] = record["public"]
            record["public"] = public
            self._seal_last()

    def restored(self, state, previous_hash, names):
        record=self.records[-1]
        record["state"]=state
        record["data_restore"]={"live_layer_sha256":previous_hash,"restored_paths":names}
        self._seal_last()

    def add_notice(self, notice):
        if notice["after_step"] != len(self.records):
            raise ValueError("Public notice does not belong to the current boundary")
        self.records[-1]["notices"].append(digest(notice))
        self._seal_last()
    def snapshot(self):
        return {"version":FORMAT,"identity":copy.deepcopy(self.identity),"records":copy.deepcopy(self.records),
                "last_link":self.records[-1]["link"] if self.records else self.start}


def checked_contract(trace, task, count):
    contract=trace.get("replay_contract")
    if contract is None:
        if trace.get("replay_format") not in (None,"legacy") or trace.get("replay_resources",{}).get("journal_version")==2:
            raise ValueError("Trace declares state evidence but does not contain it")
        return None
    if contract["version"]!=FORMAT or trace.get("replay_format")!=FORMAT:
        raise ValueError("Unsupported replay format")
    idem=contract["identity"]
    if any(idem.get(k)!=v for k,v in task_key(task).items()):
        raise ValueError("Recorded task, commit or image differs")
    if "runtime_config" in idem and idem["runtime_config"]!=digest({k:(task.image_config or {}).get(k) for k in ("entrypoint","image_env","image_user")}):
        raise ValueError("Image execution configuration changed")
    if (idem["header"]!=digest(trace["header"]) or idem["tools"]!=digest(trace["tools"])
            or idem["resources"]!=digest(trace.get("replay_resources"))):
        raise ValueError("Prompt, tools or runtime identity changed")
    records=contract["records"]
    if len(records)!=len(trace["steps"]) or not 0<=count<=len(records):raise ValueError("Invalid evidence length")
    notices={}
    for event in trace.get("public_notices",()):
        n=event.get("after_step")
        if type(n) is not int or not 1<=n<=len(records):
            raise ValueError("Invalid public notice boundary")
        notices.setdefault(n,[]).append(digest(event))
    prev=digest([FORMAT,idem])
    for i,record in enumerate(records[:count]):
        content={k:v for k,v in record.items() if k!="link"}
        if record["public"]!=row_identity(trace["steps"][i]) or record["notices"]!=notices.get(i+1,[]) or record["link"]!=digest([prev,content]):
            raise ValueError(f"Broken replay evidence at step {i+1}")
        prev=record["link"]
    if count==len(records) and prev!=contract["last_link"]:
        raise ValueError("Broken terminal evidence")
    return contract


def derive_prompt_contract(trace, task, header):
    """Validate the parent and link a derived replay view to the archived evidence."""
    parent = checked_contract(trace, task, len(trace["steps"]))
    identity = {**parent["identity"], "header": digest(header),
                "parent_header": parent["identity"]["header"],
                "parent_last_link": parent["last_link"]}
    prev = digest([FORMAT, identity])
    records = []
    for record in parent["records"]:
        contents = {k: v for k, v in record.items() if k != "link"}
        prev = digest([prev, contents])
        records.append({**contents, "link": prev})
    return {**parent, "identity": identity, "records": records, "last_link": prev}


class LayerHistory:
    """Expand the writer's deltas without transferring file bodies into the public conversation."""
    def __init__(self, initial):
        layer=initial["writable_layer"]
        self.files=dict(layer["delta"])
        self.temps=dict(initial["temp"]["delta"])
        self.previous_names = frozenset(self.files)
        self.objects=dict(initial.get("bootstrap_objects",layer.get("objects",{})))
        self._verify(initial)

    def _verify(self, state):
        if fingerprint(self.files)!=state["writable_layer"]["sha256"] or fingerprint(self.temps)!=state["temp"]["sha256"]:
            raise ValueError("Filesystem deltas do not reconstruct their recorded digest")

    def advance(self, state):
        self.previous_names = frozenset(self.files)
        layer=state["writable_layer"]
        for path, entry in layer["delta"].items():
            self.objects.pop(path,None)
            if entry is None:self.files.pop(path,None)
            else:self.files[path]=entry
        self.objects.update(layer.get("objects",{}))
        for path,entry in state["temp"]["delta"].items():
            if entry is None:self.temps.pop(path,None)
            else:self.temps[path]=entry
        self._verify(state)

    def restore(self, session, row, expected, target_files, previous_live):
        observed=session.recorder.records[-1]["state"]
        a,b=expected["writable_layer"],observed["writable_layer"]
        # Only file bodies may drift in this path. The independently verified tool call, output,
        # actual tree, exit status, shell, allocation order and absence of live child processes must agree.
        if state_difference(expected,{**observed,"writable_layer":a}):
            return []
        names=session.box.restore_data(target_files,self.objects,previous_names=self.previous_names)
        if not names:return []
        boundary=session.box.call("tree",boundary=True)
        if boundary["tree"]!=row["tree"]:raise ValueError("A data checkpoint changed the Git tree")
        restored=boundary["replay_state"]
        restored["allocations"]=observed["allocations"]
        if "terminal_stream" in observed:restored["terminal_stream"]=observed["terminal_stream"]
        if state_difference(expected,restored):raise ValueError("Data restoration failed the full boundary check")
        # Both ends of this transition have now been verified; preserve its measured post-state
        # with the delta relative to the preceding verified boundary, not to the failed attempt.
        # A previous boundary may have admitted regenerable cache variation. Compute this
        # transition against the actor's actual earlier state, never against the author's cache.
        after = session.box.writable_layer.previous
        delta = {path:value for path,value in after.items() if previous_live.get(path) != value}
        delta.update({path:None for path in previous_live.keys()-after.keys()})
        objects = {**b.get("objects",{}), **restored["writable_layer"].get("objects",{})}
        restored["writable_layer"]["delta"] = delta
        restored["writable_layer"]["objects"] = {p:stamp for p,stamp in objects.items()
            if p in delta and delta[p] and delta[p][0]=="file" and delta[p][6]==stamp}
        restored["temp"]["delta"]=observed["temp"]["delta"]
        session.last_replay_state=restored
        session.recorder.restored(restored,b["sha256"],names)
        return names


def collection_inventory(folder):
    records={}
    for f in sorted(folder.glob("*.json")):
        if (f.stem!="base" and not re.fullmatch(r"resample[0-9]+|repair[0-9]+_round[0-9]+",f.stem)):
            continue
        import json
        payload=f.read_bytes();raw=json.loads(payload)
        trace=raw.get("trace",raw)
        if not isinstance(trace,dict) or "steps" not in trace:continue
        records[f.name]={"sha256":hashlib.sha256(payload).hexdigest(),"steps":len(trace["steps"]),
                         "format":trace.get("replay_format","legacy")}
    return records


def verify_inventory(folder, summary):
    """Old collections predate the manifest; a declared inventory is mandatory and verified."""
    stamp=summary.get("replay_inventory_sha256")
    if stamp is None:return
    import json
    path=folder/"replay_inventory.json";saved=json.loads(path.read_text())
    if digest(saved)!=stamp or saved!=collection_inventory(folder):
        raise ValueError("Collected trajectory files differ from their inventory")

def restore_code_state(task, trace, count, factory):
    """Verify the patch/tree in a clean image, without claiming a restorable live conversation."""
    contract=checked_contract(trace,task,count)
    if contract:
        ref=contract["records"][count-1]["patch"] if count else save_patch("")
        patch=read_patch(ref)
        wanted=trace["steps"][count-1]["tree"] if count else contract["identity"]["initial_tree"]
    elif count and count==len(trace["steps"]) and "patch" in trace:
        patch=trace["patch"];wanted=trace["steps"][-1]["tree"]
    else:
        raise ValueError("No recorded code checkpoint for this historical prefix")
    with factory(task,"verify") as box:
        if patch.strip():
            applied=box.call("apply",kind="public_candidate",patch=patch)
            if not applied["applied"]:raise ValueError("Recorded patch does not apply to the pinned clean image")
        if box.call("tree")["tree"]!=wanted:raise ValueError("Recorded patch does not reproduce the requested Git tree")
    return patch,wanted
