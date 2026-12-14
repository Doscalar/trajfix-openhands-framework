"""OpenAI-compatible remote teachers. Model/credential routing is never sent into a sandbox."""
import json
import os
import re

from openai import OpenAI
from task import FLASH, PRO, require_submission_rule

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
# TrajFix, Appendix B.3, pp. 20–21 (system and user messages).
AUDIT = """You are an expert AI reasoning evaluator specializing in analyzing software engineering
agent trajectories. Your task is to determine whether a given corrected reasoning step
follows naturally and coherently from the prior reasoning history, or whether it
represents a "reasoning jump" -- introducing fundamentally new directions, conclusions,
or information that contradict or significantly deviate from the prior context.
Definition of a **Reasoning Jump**:
- The corrected step introduces a completely new problem diagnosis or root cause that
was never hinted at or explored in prior steps.
- The corrected step makes a fundamental change of direction (e.g., targeting a
different file, function, or subsystem) that is not motivated by prior steps.
- The corrected step references observations, findings, or external knowledge that do
not appear in the prior trajectory and are not reasonably inferable from it.
- There is a large logical gap between what was established in prior steps and what the
corrected step concludes or decides -- not merely a gap in low-level implementation
specifics.
Definition of a **Natural Continuation** (default assumption):
- The corrected step directly builds on the diagnosis, observations, code readings,
test results, or analysis established in prior steps.
- The overall direction and goal of the corrected step is clearly motivated by prior
steps, even if specific implementation details were not explicitly pre-justified.
- Implementation choices that are standard engineering practice once a direction is
established count as Natural Continuation, not Reasoning Jump.
- Early exploratory steps with few or no prior steps are Natural Continuation.
- Even if the corrected step reaches a better solution than the original step, its
overall reasoning direction is supportable from prior context.
Key principle: Judge whether the **direction and high-level decision** is grounded in
prior steps. Do NOT penalize a step merely because specific low-level implementation
details were not explicitly pre-justified. Reserve "Reasoning Jump" for cases where the
step's direction or core conclusion contradicts or substantially departs from the
established prior trajectory.
Be precise in your analysis. Point to specific prior steps as evidence for your
judgment."""
AUDIT_USER = """You are analyzing a software engineering agent trajectory. The agent has been working
step-by-step to solve a programming issue.
Below are the first {n_prior} steps of the original trajectory (displayed as Step 1
through Step {n_prior}):
=== PRIOR TRAJECTORY (Steps 1 - {n_prior}) ===
{prior_steps_text}
=== END OF PRIOR TRAJECTORY ===
A teacher model has produced a corrected version of Step {step_number} (which comes
immediately after the prior trajectory):
=== CORRECTED STEP {step_number} ===
{corrected_step_text}
=== END OF CORRECTED STEP ===
Your task: evaluate whether the corrected Step {step_number} follows **naturally and
coherently** from the prior {n_prior} steps, or whether it represents a **reasoning
jump** that introduces a fundamentally new direction, diagnosis, or conclusion that is
not grounded in the prior trajectory.
Provide your response using EXACTLY the following format (do not omit or rename these
tags):
<REASONING>
Provide a step-by-step analysis...
</REASONING>
<VERDICT>
Natural Continuation
</VERDICT>
or
<VERDICT>
Reasoning Jump
</VERDICT>
Only one of the two verdicts above is allowed inside <VERDICT>."""


def messages(system, payload):
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=True)}]


class Models:
    def __init__(self):
        self.flash = os.environ.get("TRAJFIX_TEACHER_MODEL", FLASH)
        self.pro = os.environ.get("TRAJFIX_AUDITOR_MODEL", PRO)
        # The audit role always uses its own client and public-only messages.
        url = os.environ["TRAJFIX_TEACHER_BASE_URL"]
        key = os.environ["TRAJFIX_TEACHER_API_KEY"]
        self.actor = OpenAI(base_url=url, api_key=key, max_retries=10, timeout=300)
        self.auditor = OpenAI(base_url=os.environ.get("TRAJFIX_AUDITOR_BASE_URL", url),
                              api_key=os.environ.get("TRAJFIX_AUDITOR_API_KEY", key), max_retries=10, timeout=300)
        self.seen = set()

    def complete(self, role, history, tools=None):
        if role == "rollout":
            require_submission_rule(history)
        audit = role == "audit"
        model = self.pro if audit else self.flash
        kwargs = {"tools": tools} if tools else {}
        reply = (self.auditor if audit else self.actor).chat.completions.create(
            model=model, messages=history, temperature=1.0, top_p=.95, max_tokens=32768, **kwargs)
        self.last_receipt = {"model":reply.model or "unreported", "response_id":getattr(reply,"id",None),
                             "request_id":getattr(reply,"_request_id",None),
                             "usage":reply.usage.model_dump(exclude_none=True) if getattr(reply,"usage",None) else {}}
        self.seen.add((role, model, reply.model or "unreported"))
        msg = reply.choices[0].message.model_dump(exclude_none=True)
        return msg if tools else (msg.get("content") or "")

    def action(self, history, tools):
        # DeepSeek requires the field on prior tool turns even when the service supplied no text.
        wire_history = [
            {**message, "reasoning_content": ""}
            if message.get("role") == "assistant" and message.get("tool_calls")
            and message.get("reasoning_content") is None else message
            for message in history
        ]
        return self.complete("rollout", wire_history, tools)

    def diagnose(self, payload):
        return self.complete("diagnosis", messages(DIAGNOSE, payload))

    def correct(self, payload, tools):
        # Appendix B.2 separates the proposed public reasoning/action from the corrector's own deliberation.
        system = CORRECT
        if "execution_feedback" in payload:
            system += ("\nThe previous call was rejected in the restored working tree. The execution_feedback "
                       "contains the actual tool failure. Revise your proposed step using that evidence. "
                       "If old text is missing and the replacement is already present, do not repeat the edit. "
                       "Choose a distinct action justified by the public prefix; inspecting the current working "
                       "file is appropriate when more evidence is needed. Keep private feedback out of the public explanation.")
        raw = self.complete("correction", messages(system, {**payload, "available_tools": tools}))
        return self.proposal_message(raw, payload["step"])

    @staticmethod
    def proposal_message(raw, expected_step):
        try:
            proposal = json.loads(re.sub(r"^\s*\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60\s*$", "", raw))
            if proposal.get("tool_calls"):
                return {}
            step, why, call = proposal["step_number"], proposal["reasoning"], proposal["tool_call"]
            if type(step) is not int or step != expected_step or not isinstance(why, str) or not why.strip():
                return {}
            if not isinstance(call["name"], str) or not isinstance(call["arguments"], dict):
                return {}
            return {"role": "assistant", "content": None, "reasoning_content": why,
                    "tool_calls": [{"type": "function", "function": {"name": call["name"],
                                    "arguments": json.dumps(call["arguments"], ensure_ascii=False)}}]}
        except (KeyError, TypeError, ValueError):
            return {}

    def audit(self, payload):
        history = []
        n_prior = 0
        for message in payload["prefix"]:
            if message["role"] == "assistant":
                first = n_prior + 1
                n_prior += max(1,len(message.get("tool_calls") or []))
                history.append(f"Step {first}:" if n_prior==first else
                               f"Steps {first}-{n_prior} (one reply, calls in order):")
            history.append(json.dumps(message, ensure_ascii=True))
        prompt = AUDIT_USER.format(n_prior=n_prior, step_number=n_prior + 1,
                                   prior_steps_text="\n".join(history),
                                   corrected_step_text=json.dumps(payload["proposed_step"], ensure_ascii=True))
        return self.complete("audit", [{"role": "system", "content": AUDIT}, {"role": "user", "content": prompt}])
