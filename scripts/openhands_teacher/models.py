"""OpenAI-compatible remote teachers. Model/credential routing is never sent into a sandbox."""
import json
import os
import re

from openai import OpenAI
from task import FLASH, PRO

DIAGNOSE = """Analyze the latest failed trajectory, numbered from 1. Locate its earliest actionable
error after any previously corrected prefix. Use the reference diff and test patch only to attribute
the failure. The forward suggestion must follow from the issue and observations before the error.
Do not quote hidden tests, reference lines or previously unseen implementation details. Return JSON
with error_step (integer), error_analysis, error_reason and suggested_action (nonempty strings)."""
CORRECT = """Write a single replacement step in the format of the public OpenHands history. Return JSON
with step_number, reasoning (the agent's own short public explanation), and tool_call containing name
and arguments as an object matching one supplied OpenHands function. Ground the explanation in the
issue and specific earlier observations. Choose the smallest useful step. A correcting edit is limited
to one function in one file. Match the original agent's style. Use the private suggestion only if
the public prefix supports it. Never mention the guidance or the reference."""
AUDIT = """Judge whether the proposed step's direction follows naturally from the supplied prefix.
Reject references to private guidance, invented observations, unseen answers, or an unexplained change
of diagnosis. Routine exploration
and ordinary implementation details grounded in the evidence are admissible. Return one verdict tag:
<VERDICT>Natural Continuation</VERDICT> or <VERDICT>Reasoning Jump</VERDICT>."""


def messages(system, payload):
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=True)}]


class Models:
    def __init__(self):
        self.flash = os.environ.get("TRAJFIX_TEACHER_MODEL", FLASH)
        self.pro = os.environ.get("TRAJFIX_AUDITOR_MODEL", PRO)
        if self.flash.casefold() == self.pro.casefold():
            raise ValueError("Configure a separate audit model")
        url = os.environ["TRAJFIX_TEACHER_BASE_URL"]
        key = os.environ["TRAJFIX_TEACHER_API_KEY"]
        self.actor = OpenAI(base_url=url, api_key=key, max_retries=10, timeout=300)
        self.auditor = OpenAI(base_url=os.environ.get("TRAJFIX_AUDITOR_BASE_URL", url),
                              api_key=os.environ.get("TRAJFIX_AUDITOR_API_KEY", key), max_retries=10, timeout=300)
        self.seen = set()

    def complete(self, role, history, tools=None):
        audit = role == "audit"
        model = self.pro if audit else self.flash
        kwargs = {"tools": tools} if tools else {}
        reply = (self.auditor if audit else self.actor).chat.completions.create(
            model=model, messages=history, temperature=1.0, top_p=.95, max_tokens=32768, **kwargs)
        self.seen.add((role, model, reply.model or "unreported"))
        msg = reply.choices[0].message.model_dump(exclude_none=True)
        return msg if tools else (msg.get("content") or "")

    def action(self, history, tools):
        return self.complete("rollout", history, tools)

    def diagnose(self, payload):
        return self.complete("diagnosis", messages(DIAGNOSE, payload))

    def correct(self, payload, tools):
        # Appendix B.2 separates the proposed public reasoning/action from the corrector's own deliberation.
        raw = self.complete("correction", messages(CORRECT, {**payload, "available_tools": tools}))
        try:
            proposal = json.loads(re.sub(r"^\s*\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60\s*$", "", raw))
            step, why, call = proposal["step_number"], proposal["reasoning"], proposal["tool_call"]
            if type(step) is not int or step != payload["step"] or not isinstance(why, str) or not why.strip():
                return {}
            if not isinstance(call["name"], str) or not isinstance(call["arguments"], dict):
                return {}
            return {"role": "assistant", "content": None, "reasoning_content": why,
                    "tool_calls": [{"type": "function", "function": {"name": call["name"],
                                    "arguments": json.dumps(call["arguments"], ensure_ascii=False)}}]}
        except (KeyError, TypeError, ValueError):
            return {}

    def audit(self, payload):
        return self.complete("audit", messages(AUDIT, payload))
