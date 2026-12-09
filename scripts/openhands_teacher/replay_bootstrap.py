"""Worker bootstrap. The three directories are created by their real owner at its normal allocation point."""
import json
import os
import re
import runpy
import sys
import tempfile

def main():
    names = json.loads(sys.argv[1])
    if names.pop("__journal_version__", None)==2:
        os.environ["TRAJFIX_ACTOR_JOURNAL"] = "2"
    build=names.pop("__stable_build__",None)
    if build is not None:
        if build!="source-date-serial-rust-v1":raise ValueError("Unknown build mode")
        os.environ["TRAJFIX_ACTOR_STABLE_BUILD"]=build
    seed=names.pop("__python_rng__",None)
    if seed is not None:
        if not isinstance(seed,str) or not re.fullmatch(r"[0-9a-f]{32}",seed):raise ValueError("Invalid numerical seed")
        os.environ["TRAJFIX_ACTOR_PYTHON_RNG"]=seed
    for key in ("global_editor","editor","git_index"):
        pattern = r"tmp[a-z0-9_]{8}" if key=="git_index" else r"oh_editor_history_[a-z0-9_]{8}"
        if not re.fullmatch(pattern, names[key]):
            raise ValueError("Invalid private directory name")
    if len(set(names.values())) != len(names):
        raise ValueError("Duplicate private directory names")
    original = tempfile.mkdtemp
    editors = iter((names["global_editor"], names["editor"]))
    allocated_index = False

    def allocate(suffix=None,prefix=None,dir=None):
        nonlocal allocated_index
        caller = sys._getframe(1)
        label = None
        if prefix=="oh_editor_history_" and caller.f_globals.get("__name__")=="openhands_aci.editor.history":
            label=next(editors,None)
        elif not allocated_index and dir=="/tmp" and prefix is None and suffix is None:
            outer=caller.f_back
            if (caller.f_globals.get("__name__")=="tempfile" and outer is not None
                    and outer.f_code.co_name=="__init__" and type(outer.f_locals.get("self")).__name__=="Checkout"):
                label=names["git_index"];allocated_index=True
        if label is None:
            return original(suffix=suffix,prefix=prefix,dir=dir)
        parent = dir if dir is not None else tempfile.gettempdir()
        path = os.path.join(parent, label)
        os.mkdir(path,0o700)
        return path

    tempfile.mkdtemp=allocate
    sys.argv=sys.argv[2:]
    sys.path.insert(0,os.path.dirname(sys.argv[0]))
    runpy.run_path(sys.argv[0],run_name="__main__")

if __name__=="__main__":
    main()
