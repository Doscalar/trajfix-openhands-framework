"""OpenHands 0.54 CodeAct actor on a public task, with one clean checkout per trial."""
import contextlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

WIRE = sys.stdout
if __name__ == "__main__":
    sys.stdout = sys.stderr

from eval_common import CACHE, HERE, LIMIT, POLICY_PY, ROOT, seed
from environment import TEACHER, overlay_command
from transport import Peer, serve

from actor_native import (AgentConfig, AgentFinishAction, CmdRunAction, CodeActAgent, CondensationAction,
                          CondensationRequestAction, ErrorObservation, EventSource, FileEditAction, FileReadAction,
                          FunctionCallNotExistsError, FunctionCallValidationError, Local, MessageAction, ModelResponse,
                          Registry, State, StuckDetector, codeact_user_response, perform)
from box import Box as VerifiedBox
from native_response import split_reply
from protocol import public_user


class ContextLimit(Exception):
    pass


class Policy(Local):
    def __init__(self, backend, task, trial):
        super().__init__("downstream", task["instance_id"], trial, None)
        self.backend = backend
        self.suite = task["suite"]

    def completion(self, *, messages, tools, **ignored):
        if self.count >= LIMIT:
            raise ContextLimit()
        self.count += 1
        reply = self.backend.call({"messages": messages, "tools": tools,
                                   "seed": seed(self.suite, self.name, self.trial, self.count)})
        if reply.get("stop") == "context_limit":
            raise ContextLimit()
        reasoning, text, actions = split_reply(reply["raw"])
        msg = {"role": "assistant", "content": text or None, "reasoning_content": reasoning or None}
        finish = "stop"
        if actions:
            msg["tool_calls"] = []
            finish = "tool_calls"
            for j, action in enumerate(actions):
                tag = f"call_{self.count}_{j}"
                self.reason_by_tool[tag] = reasoning
                msg["tool_calls"].append({"id": tag, "type": "function", "function": {
                    "name": action["name"], "arguments": json.dumps(action["arguments"])}})
        return ModelResponse(id=f"turn-{self.count}", model="Qwen3-8B",
                             choices=[{"index": 0, "message": msg, "finish_reason": finish}])


@contextlib.contextmanager
def workspace(public, image, state):
    if image["legacy_site"]:
        box = VerifiedBox(Path(image["legacy_site"]), state)
        try:
            yield box
        finally:
            box.close()
        return
    from replay_state import actor_resources
    from worker_mounts import runtime_mounts
    mounts = runtime_mounts("actor", actor_resources({})["sources"])
    mounts += ["--ro-bind", str(HERE/"worker_boot.py"), "/run/trajfix/boot.py"]
    cmd = overlay_command(public, image, state, ["/run/trajfix/python/bin/python3.12", "-B", "-u",
                          "/run/trajfix/boot.py", public["workdir"], public["suite"], public["base_commit"]], mounts, actor_runtime=True)
    spec = importlib.util.spec_from_file_location("eval_tool_transport", TEACHER / "box.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr)
    try:
        native = mod.Box(child)
        class Tools:
            def call(self, name, args=None):
                return native.call("export") if name == "export" else native.call("tool", name=name, args=args)
        yield Tools()
    finally:
        child.stdin.close()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        child.stdout.close()


def append(state, event, source, cause=None):
    event._id = len(state.history)
    event._source = source
    if cause is not None:
        event._cause = cause.id
    state.history.append(event)


def episode(backend, public, image, trial):
    model = Policy(backend, public, trial)
    cfg = AgentConfig(enable_browsing=False, enable_jupyter=False, enable_plan_mode=False, enable_think=False,
                      enable_mcp=False, enable_prompt_extensions=False, enable_condensation_request=False,
                      enable_cmd=True, enable_editor=True, enable_finish=True)
    agent = CodeActAgent(cfg, Registry(model))
    state = State(session_id=f"{public['suite']}-{public['instance_id']}-{trial}")
    state.iteration_flag.max_value = LIMIT
    append(state, agent.get_system_message(), EventSource.AGENT)
    if getattr(backend,"amb",False):
        from task import SUBMISSION_RULE
        prompt = (f"The repository is in {public['workdir']} with its development environment installed. "
                  f"Inspect the issue, implement the repair and verify it using the available tools. {SUBMISSION_RULE}"
                  "\n<issue_description>\n"+public["issue"]+"\n</issue_description>")
    elif public["workdir"] == "/testbed":
        prompt = public_user({"problem_statement": public["issue"], "base_commit": public["base_commit"]}, image["static"])
    else:
        prompt = (f"The repository is in {public['workdir']}. Implement the requested change and verify it. "
                  "Use finish when done.\n<issue_description>\n" + public["issue"] + "\n</issue_description>")
    append(state, MessageAction(content=prompt), EventSource.USER)
    detector = StuckDetector(state)
    stop, steps = "max_steps", 0
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="episode-") as tmp, workspace(public, image, Path(tmp)) as box:
        for step in range(1, LIMIT + 1):
            if detector.is_stuck(headless_mode=True):
                stop = "openhands_stuck"
                break
            steps = state.iteration_flag.current_value = step
            try:
                action = agent.step(state)
            except ContextLimit:
                stop = "context_limit"
                break
            except (FunctionCallNotExistsError, FunctionCallValidationError) as exc:
                append(state, ErrorObservation(content=str(exc)), EventSource.AGENT)
                continue
            append(state, action, EventSource.AGENT)
            if isinstance(action, AgentFinishAction):
                stop = "finish"
                break
            if isinstance(action, (CondensationAction, CondensationRequestAction)):
                continue
            if isinstance(action, MessageAction):
                append(state, MessageAction(content=codeact_user_response(state)), EventSource.USER)
                continue
            if not isinstance(action, (CmdRunAction, FileReadAction, FileEditAction)):
                raise ValueError("Unexpected CodeAct action " + type(action).__name__)
            append(state, perform(action, box), EventSource.ENVIRONMENT, action)
        patch = box.call("export")["patch"]
    if getattr(backend, "amb", False) and stop != "finish":
        patch = ""
    return {"patch": patch, "stop": stop, "steps": steps, "model_calls": model.count}


def main():
    with contextlib.ExitStack() as stack:
        backend = None
        def handle(job):
            nonlocal backend
            if "init" in job:
                if backend is not None:
                    raise ValueError("Actor already initialized")
                backend = Peer([str(POLICY_PY), "-B", str(HERE / "inference.py")], sys.stderr)
                backend.amb = "amb_group" in job["init"]["binding"]
                stack.callback(backend.close)
                return backend.call(job)
            return episode(backend, job["public"], job["image"], job["trial"])
        serve(handle, WIRE)


if __name__ == "__main__":
    main()
