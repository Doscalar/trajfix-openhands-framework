"""Official isolated filesystem with optional live read-only public-documentation fixtures for the evaluator."""
import hashlib
import os
import subprocess
from common500 import ROOT,STUDY,read
from trajfix_runner import Sandbox as ClassicSandbox,IMG,TASK
class OfficialSandbox(ClassicSandbox):
    def shell(self,command,data=None,timeout=90):
        config=IMG/"lowerdirs.json"
        lowers=[(ROOT/x).resolve() for x in read(config)["lowerdirs"]] if config.is_file() else [(IMG/"rootfs").resolve()]
        if not all(p.is_relative_to(ROOT/".runtime") and p.is_dir() and not any(ch in str(p) for ch in ":,") for p in lowers):
            raise ValueError("invalid official overlay lower")
        joined=":".join(map(str,lowers))
        args=["unshare","-Urnm","bash",str(ROOT/"scripts/q3add36/project_shell.sh"),joined,str(self.path),"-c",command]
        env=os.environ.copy();env.pop("DS500_FIXED_WEB",None);env.pop("DS500_IS_OFFICIAL",None)
        env["DS500_ORIGINAL_NETNS"]=os.readlink("/proc/self/ns/net")
        if getattr(self,"official_eval",False) and command=="bash -s" and isinstance(data,str) and data==read(STUDY/"private/rows"/(TASK["instance_id"]+".json"))["eval_script"]:
            env["DS500_IS_OFFICIAL"]="1"
        if (getattr(self,"official_eval",False) and command=="bash -s" and isinstance(data,str)
                and (STUDY/"runtime/public_web"/TASK["instance_id"]/"fixture.json").is_file()):
            canonical=read(STUDY/"private/rows"/(TASK["instance_id"]+".json"))["eval_script"]
            if data!=canonical:raise ValueError("external fixtures are reserved for the unmodified official script")
            env["DS500_FIXED_WEB"]="1"
        proc=subprocess.run(args,input=data,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=timeout,env=env)
        return {"returncode":proc.returncode,"output":proc.stdout}
