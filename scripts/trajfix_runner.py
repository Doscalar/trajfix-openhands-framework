"""TrajFix single-task runner on the pinned HarnessFix XML agent and SWE-bench image."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(MSWEA_SILENT_STARTUP="1", MSWEA_GLOBAL_CONFIG_DIR=str(ROOT / ".runtime/config/mini"),
                  HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", LITELLM_LOCAL_MODEL_COST_MAP="True")
import yaml
from jinja2 import Template
from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import Submitted, InterruptAgentFlow, FormatError
from minisweagent.models.utils.actions_text import parse_regex_actions, format_observation_messages

CFG = yaml.safe_load((ROOT / "vendor/HarnessFix/task_agent/mini-swe-agent/src/minisweagent/config/extra/swebench_xml.yaml").read_text())
IMG = Path(os.environ.get("TRAJFIX_IMAGE_DIR", ROOT / ".runtime/image")).resolve()
assert IMG.is_relative_to(ROOT)
TASK = json.loads((IMG / "task.json").read_text())
LIMIT = 20

def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)

def complete(messages, phase):
    clean = [{"role": m["role"], "content": m["content"]} for m in messages]
    if os.environ.get("TRAJFIX_TRANSPORT") == "direct":
        import requests
        response=requests.post("https://tokenhub.tencentmaas.com/v1/chat/completions",
            headers={"Authorization":"Bearer "+os.environ["HY4_API_KEY"]},
            json={"model":"hy4-flash","messages":clean,"temperature":0,"max_tokens":4096,"stream":False},
            timeout=(15,150))
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    # The SSH client only forwards these messages to the authorized Tencent endpoint.
    # Neither the sandbox nor the on-disk experiment needs a credential.
    print(json.dumps({"request": clean, "phase": phase}), flush=True)
    answer = json.loads(input())
    if "error" in answer:
        raise RuntimeError(answer["error"])
    return answer["content"]

class Model:
    phase = "rollout"
    def format_message(self, **kwargs):
        return kwargs
    def query(self, messages):
        content = complete(messages, self.phase)
        actions = parse_regex_actions(content, action_regex=CFG["model"]["action_regex"],
                                      format_error_template=CFG["model"]["format_error_template"])
        return {"role":"assistant", "content":content, "extra":{"actions":actions}}
    def format_observation_messages(self, message, outputs, template_vars):
        return format_observation_messages(outputs, observation_template=CFG["agent"]["action_observation_template"],
                                           template_vars=template_vars)
    def get_template_vars(self):
        return {}
    def serialize(self):
        return {"model_name":"hy4-flash"}

class Sandbox:
    def __init__(self, folder):
        self.path = folder
        folder.mkdir()
        for name in ("upper","work","merged"):
            (folder / name).mkdir()
        if not (IMG / "rootfs/.ready").is_file():
            raise ValueError("Image extraction incomplete")
    def shell(self, command, data=None, timeout=90):
        args = ["unshare","-Urnm","bash",str(ROOT/"scripts/project_shell.sh"),
                str(IMG/"rootfs"),str(self.path),"-c",command]
        p = subprocess.run(args, input=data, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace",timeout=timeout)
        return {"returncode":p.returncode,"output":p.stdout}
    def execute(self, action):
        try:
            result = self.shell(action["command"])
        except subprocess.TimeoutExpired:
            result = {"returncode":124,"output":"Command timed out"}
        lines=result["output"].lstrip().splitlines(keepends=True)
        if result["returncode"] == 0 and lines and lines[0].strip()=="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT":
            patch="".join(lines[1:])
            raise Submitted({"role":"exit","content":patch,"extra":{"exit_status":"Submitted","submission":patch}})
        return result
    def get_template_vars(self):
        return {}
    def serialize(self):
        return {"environment":"rootless OCI overlay","task_id":TASK["instance_id"]}

def new_agent(folder):
    folder.mkdir()
    agent=DefaultAgent(Model(),Sandbox(folder/"state"),
                       **{**CFG["agent"],"step_limit":LIMIT,"output_path":folder/"trajectory.json"})
    return agent

def finish(agent, folder):
    trace=agent.serialize()
    patch=trace["info"].get("submission","")
    if not patch or trace["info"].get("exit_status")!="Submitted":
        # Preserve an actual working-tree patch even if the action budget expires.
        result=agent.env.shell("git add -N . && git diff --binary HEAD")
        if result["returncode"]: raise RuntimeError(result["output"][-500:])
        patch=result["output"]
    (folder/"model.patch").write_text(patch)
    write(folder/"predictions.json",{"instance_id":TASK["instance_id"],"model_name_or_path":"hy4-flash","model_patch":patch})
    print(json.dumps({"event":"rollout_finished","folder":folder.name,"calls":agent.n_calls,"bytes":len(patch)}),flush=True)

def rollout(folder):
    a=new_agent(folder)
    a.run(TASK["problem_statement"])
    finish(a,folder)

def continue_run(agent, folder, before_step=None):
    while True:
        try:
            if before_step is not None:
                before_step(agent, folder)
            agent.step()
        except InterruptAgentFlow as exc:
            agent.add_messages(*exc.messages)
        finally:
            agent.save(agent.config.output_path)
        if agent.messages[-1]["role"]=="exit":
            break
    finish(agent,folder)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run_name")
    label=cli.parse_args().run_name
    if not re.fullmatch(r"[A-Za-z0-9_-]+",label):raise ValueError("Expected a run name")
    out=ROOT/"results"/label
    out.parent.mkdir(exist_ok=True)
    rollout(out)
