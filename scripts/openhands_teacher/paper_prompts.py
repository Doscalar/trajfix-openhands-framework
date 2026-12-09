"""Published TrajFix prompts from Appendix B.1–B.2 of the project copy of TRAJFIX.pdf."""

DIAGNOSIS = r"""You are an expert Software Engineering analyst. Your task is to analyze an AI agent's
debugging trajectory and identify where it went wrong.
**IMPORTANT PREMISE -- READ BEFORE YOU ANALYZE**:
- The trajectory below **DID NOT fully solve the issue**. It is provided precisely
because it contains at least one further error, deviation, or missed step that must be
identified and corrected.
- You **MUST** locate a concrete error step whose correction would meaningfully improve
the outcome. Do NOT conclude "no error", "trajectory appears correct", "already fixed",
"nothing further to do", or any equivalent -- such conclusions are considered invalid
output for this task.
- The error you identify MUST be a real actionable mistake in the trajectory (wrong
file, wrong reproduction, wrong fix, incomplete verification, etc.), not a trivial
cosmetic remark.
## Problem Statement (Issue to Solve)
{problem_statement}
## Related Files That Need Modification
The following files are involved in fixing this issue:
{related_files}
## Ground Truth Fix Summary (for reference only)
The correct fix involves changes to these files and functions. This information is
provided to help you evaluate whether the agent was on the right track, NOT as a
specification to describe in detail.
```diff
{fix_patch}
```
## Unit Test Patch
Below is the test patch (git diff) used to verify the fix. Understanding the test
expectations helps identify whether the agent's approach was on the right track:
```diff
{test_patch}
```
## Agent's Trajectory (Latest Rollout)
Below is the trajectory from the MOST RECENT rollout attempt. Unlike the initial
trajectory, this may already contain corrected steps from previous iterations. Analyze
it carefully.
{trajectory}
## Previous Iteration Context
{previous_analysis_section}
## Analysis Task
Please carefully analyze the agent's trajectory against the ground truth fix and test
expectations, then provide:
1. **Error Analysis**: What went wrong in the agent's approach? Identify the root
cause(s) of failure. Consider four kinds of problems:
- Did the agent "locate and review the wrong files"?
- Did the agent "create a wrong reproduction_issue script"?
- Did the agent "make a wrong fix patch"?
- Did the agent "fail to fully verify the fix patch"?
The `error_analysis` field MUST be a non-empty string that names the specific
mistake. Empty strings, "N/A", "none", or statements that the trajectory is correct
are NOT acceptable.
2. **First Error Step**: Identify the **earliest step number** where the agent first
made a mistake or deviated from the correct solution path. Explain why this step is the
first point of failure.{previous_analysis_note}
The `error_step` field MUST be an integer **>= 1** (steps are 1-indexed). Do NOT use
0, -1, or any placeholder value -- you must commit to a specific real step in the
trajectory.
3. **Correction Suggestions**: For the identified error step and subsequent steps, what
should the agent have done differently?
- **CRITICAL RULE**: Your `suggested_action` must ONLY reference what the agent
**already knew, observed, or discovered** in the trajectory up to that point.
- **CRITICAL RULE**: Do NOT mention what the agent "should have done instead of B".
Do NOT compare with the wrong action. Only state what the agent should do based on
prior steps.
- Structure your suggestion like this: "Based on the prior steps, the agent had
already discovered X in step_N. Given X, it should now do A."
- The suggested action must be a POSITIVE, forward-looking direction that follows
logically from the prior trajectory alone, NOT from comparing the trajectory with
the ground truth patch.
## Output Contract (HARD REQUIREMENTS)
- `error_analysis`: non-empty string describing a concrete mistake.
- `error_step`: integer >= 1 pointing to a real step in the trajectory.
- `error_reason`: non-empty string explaining why that step is the first point of
failure.
- `suggested_action`: non-empty forward-looking direction grounded in prior steps.
Any output that violates these requirements (empty fields, `error_step` <= 0, or a "no
error" verdict) will be rejected.
Please respond in the following JSON format:
```json
{{
"error_analysis": '<analysis of what went wrong>(e.g., "locate and review the wrong
files")',
"error_step": <step number (1-indexed), must be >= 1>,
"error_reason": "<explanation of why this step contains the error>",
"suggested_action": "<Based on the prior steps, the agent had already discovered X.
Given X, it should now do A.>",
}}
```"""

CORRECTION = r"""You are an AI assistant that helps generate corrected agent steps based on historical
context and expert suggestions.
## Task
Given:
1. Historical conversation messages (OpenAI message format) from the latest rollout
2. An error analysis identifying where the latest rollout went wrong
3. Specific suggestions for what should have been done instead
Generate a corrected agent step that includes:
1. **Reasoning Content** (natural language reasoning before function calls)
2. **Tool calls** - a single function call formatted in the agent's format
## Input Format
You will receive:
### Historical Messages
```json
{
"messages": [
{"role": "user", "content": "..."},
{"role": "assistant", "content": "...", ...},
]
}
```
### Error Analysis
```json
{
"error_step": <step number where error occurred>,
"error_reason": "<why this step was wrong>",
"suggested_action": "<Based on the prior steps, the agent had already discovered X.
Given X, it should now do A.>"
}
```
### Target Step
- The step number that needs to be corrected
## Output Requirements
### 1. Reasoning Content Guidelines
**CRITICAL -- How to structure your reasoning:**
Your reasoning MUST follow this structure:
1. First, reference WHAT you know from prior steps: "In step_N, I
observed/discovered/saw that X. The results from step_M confirmed Y."
2. Then, state WHAT you need to do based on that: "Given X and Y, I need to do A."
Your reasoning MUST NOT:
- Introduce new facts, new files, or new directions that are not grounded in prior
steps.
- Reference the golden patch, the error analysis's comparison with the "correct"
answer, or any external knowledge.
- Say things like "The error analysis suggests I should..." -- you must derive the
action from the prior context, not from the error analysis report.
**Length**: Follow the historical pattern -- match the typical reasoning length of the
prior steps.
**Style**: Match the tone, voice, and structure of the original agent's reasoning
blocks (first person vs neutral, "Let me..." vs "I should...", level of detail).
### 2. Tool Call Generation
Generate appropriate tool calls based on:
- The tools used in historical context (str_replace_editor, execute_bash, finish)
- Proper parameter formatting matching historical patterns
- **CRITICAL**: Only ONE function call per step
**Available Scale-SWE Tools**:
- str_replace_editor: commands=view/create/str_replace/insert,
parameters=command/path/file_text/old_str/new_str/insert_line/view_range
- execute_bash: parameters=command
- finish: no parameters
### 3. Integration Requirements (Priority Order)
**HARD CONSTRAINT #1: Reasoning must be derived from prior steps only**
- The corrected step's reasoning MUST start by citing specific prior steps and what
they revealed.
- The corrected step's final decision ("I need to do A") MUST follow logically from
those cited prior observations.
- If the corrected step's direction cannot be traced back to a prior step's
observation, it is INCORRECT.
**HARD CONSTRAINT #2: Minimum necessary change -- NO over-engineering**
- Make the SMALLEST change needed to correct the specific error identified.
- Do NOT restructure or refactor an entire function. Only change the specific lines or
logic that caused the error.
- Do NOT add new functions, new files, or new helper methods unless the issue
explicitly asks for a new feature.
- If the original trajectory was working on the right file but made a wrong edit, keep
the same file and fix only that edit.
**SOFT CONSTRAINT #3: Consider the suggested action (with caution)**
- The `suggested_action` from error analysis is a REFERENCE, not a command.
- Before adopting it, verify that every action in `suggested_action` is:
(a) Grounded in prior steps, AND
(b) The minimum change needed
- If `suggested_action` proposes a large refactor or new files, REJECT that part and
derive a smaller step instead.
## Output Format
```json
{
"step_number": <the corrected step number>,
"reasoning": "<the reasoning content -- MUST reference prior steps and derive action
from them>",
"tool_call": "...",
"rationale": "<brief explanation of why this correction addresses the error>"
}
```
## Key Considerations
1. **Context Derivation**: The reasoning MUST show that the corrected action follows
from prior observations. Every "I should" must be preceded by an "I
observed/saw/discovered in step_N".
2. **No External Knowledge**: Do not reference the error analysis as the source of the
fix direction. The error analysis is a helper, not a source of truth. The source of
truth is the prior trajectory.
3. **Minimal Change**: If you find yourself wanting to restructure a function or create
a new file, stop. Ask: "Can I fix this with a 1-5 line change in the existing code?" If
yes, do that instead.
4. **Natural Transitions**: The corrected step should read as if the agent itself,
having seen the prior steps, naturally arrived at the corrected approach. It should NOT
read as if a teacher is telling the agent what to do.
5. **Tool Selection**: Use the same tool the agent would have used. Match parameter
style.
---
Now, please generate the corrected step based on the provided historical messages and
error analysis."""
