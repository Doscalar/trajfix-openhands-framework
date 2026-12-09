"""Replay the archived public event stream through the actual OpenHands serializer, without executing tools or calling a model."""
import re
from native import FORMAT_ERRORS, Session
from task import ACTION_SECONDS, MAX_STEPS, read
from tool_batches import replay_action


class ArchivedTools:
    replay_resources={}
    initial_replay_state=None

    def prepare(self, row, status):
        self.row=row
        self.status=status
        self.calls=0

    def call(self,op,**payload):
        self.calls+=1
        if op=="tree" and self.row["observation"] is None:
            return {"tree":self.row["tree"]}
        if op!="tool":
            raise ValueError("Unexpected operation in transcript")
        if payload["name"]!=self.row["action"]["tool_calls"][0]["function"]["name"]:
            raise ValueError("Unexpected public tool in transcript")
        if payload["name"]=="execute_bash" and payload["args"].get("timeout",ACTION_SECONDS)>ACTION_SECONDS:
            raise ValueError("A command exceeded the configured execution timeout")
        return {"content":self.row["tool_output"],"tree":self.row["tree"],
                "rc":self.status["exit_code"],"tool_error":self.status["tool_error"]}


def archived_status(row):
    if row["observation"] is None:return {"exit_code":None,"tool_error":False}
    output=row["observation"]["content"]
    rc=re.search(r"\[Command finished with exit code (-?\d+)\]\s*$",output)
    if rc:return {"exit_code":int(rc[1]),"tool_error":False}
    raw=row.get("tool_output","")
    tool_error=raw.startswith(("No replacement was performed","ERROR:","Error:"))
    return {"exit_code":1 if tool_error else 0,"tool_error":tool_error}


def verify_requests(task,trace,n,work,model,limit=None,*,prefix_status=None):
    if trace["header"]!=[m for m in trace["header"] if m["role"] in ("system","user")]:
        raise ValueError("Unexpected extra public header")
    box=ArchivedTools()
    s=Session(task,model,box,paper_tools=True)
    if s.header!=trace["header"] or s.tools!=trace["tools"]:
        raise ValueError("Different OpenHands prompt or tools")
    prefix=trace["steps"][:max(0,n-1)]
    for i,row in enumerate(trace["steps"],1):
        if limit and i>limit:break
        status=read(work/"actions"/f"{i:04}.json")["tool_status"] if i>=n else (prefix_status[i] if prefix_status is not None else archived_status(row))
        box.prepare(row,status)
        if i<n:
            live=replay_action(s,prefix,i)
        elif i==n:
            live=s.step(row["action"])
        elif s.agent.pending_actions:
            live=s.step()
        else:
            receipts=sorted(model.folder.glob(f"rollout_{i-1:03}_*.json"))
            if not receipts:raise ValueError(f"Missing sampled action {i}")
            live=None
            for attempt in range(1,len(receipts)+1):
                try:live=s.step()
                except FORMAT_ERRORS:continue
                if attempt!=len(receipts):raise ValueError(f"Extra sampled alternative at {i}")
                break
            if live is None:raise ValueError(f"Missing valid continuation action {i}")
        if live!=row or box.calls!=1:
            raise ValueError(f"Public OpenHands event {i} differs from the actual recorded transaction")
    if not limit:
        if trace["stop"]=="format_limit":
            count=len(trace["steps"])
            pending=sorted(model.folder.glob(f"rollout_{count:03}_*.json"))
            if len(pending)!=10:raise ValueError("Incomplete evidence for repeated format failures")
            for _ in pending:
                try:s.step()
                except FORMAT_ERRORS:continue
                raise ValueError("A formally valid tool call was recorded as a format failure")
        if trace["stop"]=="finish" and trace["steps"][-1]["observation"] is not None:
            raise ValueError("A claimed finish lacks its model action")
        if trace["stop"]=="step_limit" and len(trace["steps"])!=MAX_STEPS:
            raise ValueError("Premature step-limit result")
    return len(s.steps)
