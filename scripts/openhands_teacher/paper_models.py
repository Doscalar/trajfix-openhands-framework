"""TrajFix Appendix B prompts and private, per-attempt receipts for fresh teacher samples."""
import ast
import collections
from contextvars import ContextVar
import json
import re
from pathlib import Path

from models import Models, messages
from paper_prompts import CORRECTION, DIAGNOSIS
from task import digest, read, save

# Scoped to one experiment worker. Other callers retain the paper defaults.
request_guard = ContextVar("trajfix_request_guard", default=None)


def native_correction(raw, expected_step):
    """Decode the appendix's string tool_call or the equivalent OpenAI function object."""
    try:
        outer=json.loads(re.sub(r"^\s*\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60\s*$","",raw))
        if outer.get("tool_calls"):
            return {}
        call=outer["tool_call"]
        if isinstance(call,str):
            encoded=call.strip()
            if re.fullmatch(r"[A-Za-z_]\w*",encoded):
                arg_keys=[key for key in ("tool_call_args","arguments") if key in outer]
                if len(arg_keys)!=1:return {}
                encoded=json.dumps({"name":encoded,"arguments":outer[arg_keys[0]]})
            try:
                call=json.loads(encoded)
            except ValueError:
                literal=re.fullmatch(r"([A-Za-z_]\w*)\s*\((.*)\)",encoded,flags=re.S)
                if literal is None:return {}
                try:
                    args=json.loads(literal[2].strip() or "{}")
                except ValueError:
                    # Accept literal keyword arguments. Arbitrary Python expressions are never executed.
                    tree=ast.parse(encoded,mode="eval").body
                    if not isinstance(tree,ast.Call) or not isinstance(tree.func,ast.Name):return {}
                    if len(tree.args)==1 and not tree.keywords:args=ast.literal_eval(tree.args[0])
                    elif not tree.args and all(k.arg for k in tree.keywords):
                        args={k.arg:ast.literal_eval(k.value) for k in tree.keywords}
                        if len(args)!=len(tree.keywords):return {}
                    else:return {}
                call={"name":literal[1],"arguments":args}
        if isinstance(call,list) and len(call)==1:call=call[0]
        if not isinstance(call,dict):return {}
        if "function" in call:call=call["function"]
        if not isinstance(call,dict) or not isinstance(call.get("name"),str):return {}
        args=call["arguments"]
        if isinstance(args,str):args=json.loads(args)
        outer["tool_call"]={"name":call["name"],"arguments":args}
        return Models.proposal_message(json.dumps(outer,ensure_ascii=True),expected_step)
    except (TypeError,ValueError,KeyError,SyntaxError,RecursionError):
        return {}


class PaperModels(Models):
    def __init__(self):
        super().__init__()
        self.journal = None
        self.calls = collections.Counter()

    def begin_round(self, folder):
        self.journal = Path(folder)/"private"/"requests"
        self.journal.mkdir(mode=0o700,parents=True,exist_ok=True)
        self.calls.clear()

    def complete(self, role, history, tools=None):
        if self.journal is None:
            return super().complete(role,history,tools)
        prior = sum(len(m.get("tool_calls") or []) for m in history if m["role"]=="assistant")
        if role=="rollout":
            if [m for m in history if m["role"]=="user"][1:]:
                raise ValueError("Paper rollout received an additional user message")
        group = (role,prior)
        self.calls[group] += 1
        file = self.journal/f"{role}_{prior:03}_{self.calls[group]:02}.json"
        model = self.pro if role=="audit" else self.flash
        signature=digest([model,role,history,tools,1.0,.95,32768])
        if file.is_file():
            previous=read(file)
            if request_guard.get() is not None:
                request_guard.get().validate(previous)
            if previous["input_sha256"]!=signature:
                raise ValueError("Inputs changed while resuming a recorded model decision")
            self.seen.add((role,model,previous["model"]))
            return previous["output"]
        guard = request_guard.get()
        if guard is not None:
            guard.before(history, tools)
        output=super().complete(role,history,tools)
        receipt={**self.last_receipt,"role":role,"requested":model,"prior_tools":prior,
                 "input_sha256":signature,"output":output}
        save(file,receipt)
        if guard is not None:
            guard.after(receipt)
        return output

    def diagnose(self, payload):
        gold=payload["reference_patch"]
        related=re.findall(r"(?m)^\+\+\+ b/(.+)$",gold)
        for name in re.findall(r"(?m)^--- a/(.+)$",gold):
            if name not in related:
                related.append(name)
        prior=payload["previous_diagnosis"]
        prompt=DIAGNOSIS.format(problem_statement=payload["issue"],related_files="\n".join(related),
            fix_patch=gold,test_patch=payload["test_patch"],trajectory=json.dumps(payload["trajectory"],ensure_ascii=True),
            previous_analysis_section=json.dumps(prior,ensure_ascii=True) if prior else "Initial failed rollout.",
            previous_analysis_note=(f" The previous correction at step {prior['error_step']} is preserved; locate a later error." if prior else ""))
        return self.complete("diagnosis",[{"role":"user","content":prompt}])

    def correct(self, payload, tools):
        # The appendix's tool_call placeholder is serialized against the supplied native schema.
        data={"messages":payload["prefix"],"wrong_step":payload["wrong_step"],"step_number":payload["step"],
              "error_analysis":{"error_step":payload["step"],"error_reason":payload["error_reason"],
                                "suggested_action":payload["suggested_action"]},
              "available_tools":tools,"tool_call_format":{"name":"<native tool name>","arguments":{}}}
        data["edit_scope"]="The correction may edit at most one function in one file. New and deleted functions also count. A non-editing tool call is allowed."
        if payload.get("scope_retry"):
            data["scope_retry"]="The preceding proposal failed the one-file, one-function scope check. Generate a new correction using the same public prefix."
        raw=self.complete("correction",messages(CORRECTION,data))
        return native_correction(raw,payload["step"])
