"""Upstream OpenHands CodeAct agent with one native action and one real observation per step."""
import copy
import json
import math
from uuid import uuid4

import jsonschema
from litellm import ModelResponse
from openhands.agenthub.codeact_agent.codeact_agent import CodeActAgent
from openhands.controller.state.state import State
from openhands.core.config import AgentConfig, LLMConfig
from openhands.core.exceptions import FunctionCallValidationError, FunctionCallNotExistsError
from openhands.events.action import AgentFinishAction, CmdRunAction, FileEditAction, FileReadAction, MessageAction
from openhands.events.event import EventSource, FileEditSource, FileReadSource
from openhands.events.observation import CmdOutputObservation, FileEditObservation, FileReadObservation
from openhands.events.observation.error import ErrorObservation
from openhands.llm.llm import LLM

from task import ACTION_SECONDS, MAX_STEPS, TOOLS
from tool_batches import group_end, group_message
from replay_contract import FORMAT, Recorder


class BadAction(ValueError):
    pass


FORMAT_ERRORS = (BadAction, FunctionCallValidationError, FunctionCallNotExistsError)


def text_content(value):
    if isinstance(value, list):
        return "\n".join(s["text"] for s in value if s.get("type") == "text")
    return value or ""


def native_message(raw, schemas, index, *, cap_at_execution=False):
    calls = raw.get("tool_calls") or []
    if len(calls) != 1:
        raise BadAction("Exactly one native tool call is required")
    try:
        fn = calls[0]["function"]
        spec = next(t["function"] for t in schemas if t["function"]["name"] == fn["name"])
        args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
        jsonschema.validate(args, spec["parameters"])
        if not isinstance(args, dict) or set(args) - set(spec["parameters"].get("properties", {})):
            raise BadAction("Unexpected tool arguments")
        if fn["name"] == "execute_bash" and "timeout" in args:
            seconds=float(args["timeout"])
            if not math.isfinite(seconds) or seconds<=0 or (seconds>ACTION_SECONDS and not cap_at_execution):
                raise BadAction("Invalid shell timeout")
    except (KeyError, StopIteration, TypeError, ValueError, jsonschema.ValidationError) as exc:
        raise BadAction(f"Invalid OpenHands function or arguments: {type(exc).__name__}") from exc
    out = {"role": "assistant", "content": text_content(raw.get("content")) or None,
           "tool_calls": [{"id": f"call_{index}", "type": "function", "function": {
               "name": fn["name"], "arguments": json.dumps(args, ensure_ascii=False, sort_keys=True)}}]}
    if isinstance(raw.get("reasoning_content"), str):
        out["reasoning_content"] = raw["reasoning_content"]
    return out


def rollout_message(raw, schemas, index, *, cap_at_execution=False, recorded_batch=False):
    """Validate the complete response atomically before the upstream agent queues its actions."""
    calls = raw.get("tool_calls") or []
    if len(calls) <= 1 and not recorded_batch:
        return native_message(raw, schemas, index, cap_at_execution=cap_at_execution)
    if not calls:
        raise BadAction("At least one native tool call is required")
    normalized = []
    ids = set()
    for offset, call in enumerate(calls):
        if not isinstance(call, dict) or call.get("type", "function") != "function":
            raise BadAction("Invalid native tool call")
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id or call_id in ids:
            raise BadAction("A tool batch requires distinct, nonempty call IDs")
        single = native_message({"tool_calls": [call]}, schemas, index + offset, cap_at_execution=cap_at_execution)
        item = single["tool_calls"][0]
        item["id"] = call_id
        # Raw JSON is part of the provider's message. Keep its spelling after schema validation.
        if isinstance(call["function"]["arguments"], str):
            item["function"]["arguments"] = call["function"]["arguments"]
        ids.add(call_id)
        normalized.append(item)
    reply = {"role": "assistant", "content": text_content(raw.get("content")) or None, "tool_calls": normalized}
    if isinstance(raw.get("reasoning_content"), str):
        reply["reasoning_content"] = raw["reasoning_content"]
    return reply


class NativeLLM:
    def __init__(self, models, *, paper_tools=False):
        self.models = models
        self.paper_tools = paper_tools
        self.config = LLMConfig(model="openai/" + models.flash.lower(), temperature=1.0, top_p=.95,
                                max_message_chars=30000, max_output_tokens=32768)
        self.reasons = {}
        self.injected = None
        self.index = 0
        self.last = None
        self.response_start = 0
        self.grouped = False
        self.inject_batch = False

    def get_llm_from_agent_config(self, *args, **kwargs):
        return self

    def is_function_calling_active(self):
        return True

    def vision_is_active(self):
        return False

    def is_caching_prompt_active(self):
        return False

    def format_messages_for_llm(self, messages):
        rows = LLM.format_messages_for_llm(self, messages)
        first_step = 1
        for row in rows:
            row["content"] = text_content(row.get("content"))
            calls = row.get("tool_calls") or []
            if calls:
                key = (first_step, calls[0]["id"])
                if key in self.reasons:
                    row["reasoning_content"] = self.reasons[key]
                first_step += len(calls)
        return rows

    def completion(self, *, messages, tools, **ignored):
        supplied, recorded_batch = self.injected, self.inject_batch
        self.injected, self.inject_batch = None, False
        if supplied is None or recorded_batch:
            raw = self.models.action(messages, tools) if supplied is None else supplied
            message = rollout_message(raw, tools, self.index, cap_at_execution=self.paper_tools,
                                      recorded_batch=recorded_batch)
        else:
            message = native_message(supplied, tools, self.index, cap_at_execution=self.paper_tools)
        self.last = message
        self.response_start = self.index
        self.grouped = recorded_batch or len(message["tool_calls"]) > 1
        if "reasoning_content" in message:
            self.reasons[(self.response_start,message["tool_calls"][0]["id"])] = message["reasoning_content"]
        return ModelResponse(id="response_" + str(self.index), model=self.models.flash,
                             choices=[{"index": 0, "message": self.last, "finish_reason": "tool_calls"}])


class Session:
    def __init__(self, task, models, box, *, paper_tools=False):
        self.box = box
        self.task = task
        self.llm = NativeLLM(models,paper_tools=paper_tools)
        cfg = AgentConfig(enable_browsing=False, enable_jupyter=False, enable_plan_mode=False,
                          enable_think=False, enable_mcp=False, enable_prompt_extensions=False,
                          enable_condensation_request=False, enable_cmd=True, enable_editor=True, enable_finish=True)
        self.agent = CodeActAgent(cfg, self.llm)
        self.tools = copy.deepcopy(self.agent.tools)
        # The paper also shows finish() without a message. CodeAct accepts both forms.
        finish = next(t for t in self.tools if t["function"]["name"] == "finish")
        finish["function"]["parameters"]["required"] = []
        self.agent.tools = self.tools
        if {t["function"]["name"] for t in self.tools} != TOOLS:
            raise RuntimeError("Installed OpenHands tool contract differs from the teacher protocol")
        self.state = State(session_id=uuid4().hex)
        self.state.iteration_flag.max_value = MAX_STEPS
        self.append(self.agent.get_system_message(), EventSource.AGENT)
        self.user = MessageAction(content=task.public_prompt())
        self.append(self.user, EventSource.USER)
        self.header = self.visible()
        self.steps = []
        self.replay_notes = []
        self.public_notices = []
        self.deferred_notices = []
        self.public_watch = None
        self.last_tool_status = {"exit_code": None, "tool_error": False}
        self.last_replay_state = getattr(box, "initial_replay_state", None)
        self.recorder = None
        if getattr(box, "replay_resources", {}).get("journal_version") == 2:
            if self.last_replay_state is None:
                raise RuntimeError("New actor started without an initial state receipt")
            self.recorder = Recorder(task, box, self.header, self.tools)

    def append(self, event, source, cause=None):
        event._source = source
        event._id = len(self.state.history)
        if cause is not None:
            event._cause = cause.id
        self.state.history.append(event)

    def visible(self):
        messages = self.agent._get_messages(self.state.history, self.user)
        return self.llm.format_messages_for_llm(messages)

    def last_observation(self):
        # Upstream withholds the assistant batch from wire history until every result is in.
        # Use its observation serializer directly to save an intermediate, ID-bound tool event.
        obs = self.state.history[-1]
        table = {}
        memory = self.agent.conversation_memory
        memory._process_observation(obs, table, max_message_chars=self.llm.config.max_message_chars,
                                    vision_is_active=self.llm.vision_is_active(),
                                    enable_som_visual_browsing=memory.agent_config.enable_som_visual_browsing,
                                    current_index=len(self.state.history)-1, events=self.state.history)
        message = table[obs.tool_call_metadata.tool_call_id]
        return self.llm.format_messages_for_llm([message])[0]

    def close_pending_batch(self):
        """Fork at the last executed action. No later action from the old reply is dispatched."""
        if not self.agent.pending_actions:
            return
        start = self.llm.response_start
        executed = group_message(self.steps[start-1:])
        response_id = "response_" + str(start)
        cropped = ModelResponse(id=response_id, model=self.llm.models.flash,
                                choices=[{"index":0,"message":executed,"finish_reason":"tool_calls"}])
        for event in self.state.history:
            metadata = getattr(event,"tool_call_metadata",None)
            if metadata is not None and metadata.model_response.id == response_id:
                metadata.model_response = cropped
                metadata.total_calls_in_response = len(executed["tool_calls"])
        self.agent.pending_actions.clear()
        self.llm.last = executed
        self.flush_notices()

    def flush_notices(self):
        if self.agent.pending_actions or not self.deferred_notices:
            return
        pending, self.deferred_notices = self.deferred_notices, []
        if self.steps[-1]["observation"] is not None:
            for origin, text in pending:
                self.add_public_notice(origin,text)

    def add_public_notice(self, origin, text):
        if origin not in ("continuation_review", "public_test") or not isinstance(text,str) or not text:
            raise ValueError("Invalid public controller message")
        if not self.steps or self.steps[-1]["observation"] is None:
            raise ValueError("Public feedback requires a completed, nonterminal tool turn")
        if self.agent.pending_actions:
            self.deferred_notices.append((origin,text))
            return
        self.append(MessageAction(content=text), EventSource.USER)
        wire = self.visible()[-1]
        if wire.get("role") != "user" or wire.get("content") != text:
            raise RuntimeError("OpenHands did not serialize the public controller message exactly")
        notice = {"after_step":len(self.steps),"origin":origin,"message":copy.deepcopy(wire)}
        self.public_notices.append(notice)
        if self.recorder is not None:
            self.recorder.add_notice(notice)

    def step(self, forced=None, *, replay_shell_args=None, replay_allocations=None,
             _replay_reply=None, _queued_replay=False):
        index = len(self.steps) + 1
        if index > MAX_STEPS or (self.steps and self.steps[-1]["observation"] is None):
            raise RuntimeError("Cannot extend a terminal trajectory")
        if _replay_reply is not None and (forced is not None or self.agent.pending_actions):
            raise ValueError("Cannot inject a second response into a pending batch")
        if _queued_replay and (forced is not None or not self.agent.pending_actions):
            raise ValueError("No recorded action is pending")
        if forced is not None and self.agent.pending_actions:
            # An invalid replacement must neither execute an action nor consume the old queue.
            native_message(forced,self.tools,index,cap_at_execution=self.llm.paper_tools)
            self.close_pending_batch()
        replaying = forced is not None or _replay_reply is not None or _queued_replay
        self.llm.index = self.state.iteration_flag.current_value = index
        self.llm.injected = _replay_reply if _replay_reply is not None else forced
        self.llm.inject_batch = _replay_reply is not None
        act = self.agent.step(self.state)
        metadata = act.tool_call_metadata
        offset = index - self.llm.response_start
        call = self.llm.last["tool_calls"][offset]
        if (metadata is None or metadata.tool_call_id!=call["id"] or
                metadata.function_name!=call["function"]["name"]):
            raise RuntimeError("Upstream dispatched a different native action")
        msg = {"role":"assistant","content":self.llm.last["content"] if offset==0 else None,
               "tool_calls":[copy.deepcopy(call)]}
        if offset==0 and "reasoning_content" in self.llm.last:
            msg["reasoning_content"] = self.llm.last["reasoning_content"]
        self.append(act, EventSource.AGENT)
        if isinstance(act, AgentFinishAction):
            self.last_tool_status = {"exit_code": None, "tool_error": False}
            result = self.box.call("tree", boundary=True) if self.recorder is not None else self.box.call("tree")
            row = {"action": msg, "observation": None, "tree": result["tree"]}
        else:
            call = msg["tool_calls"][0]["function"]
            args = json.loads(call["arguments"])
            if replay_shell_args is not None:
                if not replaying or call["name"] != "execute_bash":
                    raise ValueError("Deterministic allocation is only available for a replayed shell action")
                args = replay_shell_args
            if self.llm.paper_tools and call["name"]=="execute_bash" and args.get("timeout") is not None:
                args={**args,"timeout":min(ACTION_SECONDS,float(args["timeout"]))}
            effect_args = {}
            if replay_allocations is not None:
                if not replaying or self.recorder is None:
                    raise ValueError("Allocation replay requires a forced action and a matching actor")
                effect_args["replay_allocations"] = replay_allocations
            result = self.box.call("tool", name=call["name"], args=args, **effect_args)
            self.last_tool_status = {"exit_code": result["rc"], "tool_error": bool(result.get("tool_error"))}
            if self.last_tool_status["tool_error"]:
                obs = ErrorObservation(content=result["content"])
            elif isinstance(act, CmdRunAction):
                obs = CmdOutputObservation(content=result["content"], command=act.command, exit_code=result["rc"])
            elif isinstance(act, FileReadAction):
                obs = FileReadObservation(content=result["content"], path=act.path, impl_source=FileReadSource.OH_ACI)
            elif isinstance(act, FileEditAction):
                obs = FileEditObservation(content=result["content"], path=act.path, impl_source=FileEditSource.OH_ACI)
            else:
                raise RuntimeError(f"Unsupported OpenHands action: {type(act)}")
            obs.tool_call_metadata = act.tool_call_metadata
            self.append(obs, EventSource.ENVIRONMENT, act)
            observation = self.last_observation()
            if observation.get("role") != "tool" or observation.get("tool_call_id") != msg["tool_calls"][0]["id"]:
                raise RuntimeError("OpenHands failed to serialize the tool observation")
            row = {"action": msg, "observation": observation, "tree": result["tree"],
                   "tool_output": result["content"]}
        if self.llm.grouped:
            row["batch_start"] = self.llm.response_start
        self.steps.append(row)
        self.last_replay_state = result.get("replay_state")
        if self.recorder is not None:
            self.recorder.add(row, self.last_tool_status, self.last_replay_state)
        if row["observation"] is None:
            self.close_pending_batch()
        self.flush_notices()
        if self.public_watch is not None:
            self.public_watch.after_step(self,row)
        return row

    def rollout(self):
        stop = "step_limit"
        while len(self.steps) < MAX_STEPS:
            if self.steps and self.steps[-1]["observation"] is None:
                break
            for _ in range(10):
                try:
                    self.step()
                    break
                except FORMAT_ERRORS:
                    continue
            else:
                stop = "format_limit"
                break
        if self.steps and self.steps[-1]["observation"] is None:
            stop = "finish"
        self.close_pending_batch()
        return self.snapshot(stop)

    def snapshot(self, stop):
        extra = {"public_notices":copy.deepcopy(self.public_notices)} if self.public_notices else {}
        if any("batch_start" in row for row in self.steps):
            extra["tool_batch_format"] = "openhands-queued-v1"
        if self.recorder is not None:
            extra.update(replay_format=FORMAT, replay_contract=self.recorder.snapshot())
        return {**extra, "header": self.header, "tools": self.tools, "steps": list(self.steps), "policy_model": self.llm.models.flash,
                "replay_resources": getattr(self.box, "replay_resources", {}),
                "stop": stop, "replay_observation_variations": self.replay_notes,
                "patch": self.box.call("export")["patch"]}


def messages_before(trace, count):
    messages = list(trace["header"])
    notices = notices_by_step(trace)
    steps = trace["steps"]
    if not 0 <= count <= len(steps):
        raise ValueError("Invalid message prefix length")
    first = 0
    while first < count:
        end = group_end(steps,first,count)
        group = steps[first:end]
        assistant = group_message(group) if "batch_start" in group[0] else group[0]["action"]
        messages.append(assistant)
        for number, step in enumerate(group,first+1):
            if step["observation"] is not None:
                messages.append(step["observation"])
            if number<end and notices.get(number):
                raise ValueError("A controller message cannot divide pending tools within a reply")
            messages.extend(event["message"] for event in notices.get(number, ()))
        first = end
    return messages


def notices_by_step(trace):
    notices = {}
    for event in trace.get("public_notices", ()):
        i = event["after_step"]
        if (type(i) is not int or not 1 <= i <= len(trace["steps"])
                or trace["steps"][i-1]["observation"] is None
                or event["origin"] not in ("continuation_review","public_test")
                or event["message"].get("role") != "user" or not isinstance(event["message"].get("content"),str)):
            raise ValueError("Invalid public notice in trace")
        notices.setdefault(i, []).append(event)
    return notices
