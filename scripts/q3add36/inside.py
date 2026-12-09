"""JSON-line transport for terminal and upstream file editor inside a single isolated SWE checkout."""
import base64
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pty
import re
import resource
import secrets
import select
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import time
ROOT=Path('/testbed')
class Terminal:
    def prompt_probe(self):
        return ""
    def command_file(self, cmd):
        with tempfile.NamedTemporaryFile(mode="w",dir="/tmp",prefix="ohcmd_",delete=False) as script:
            script.write(cmd)
            return script.name
    def __init__(self):
        self.master,self.slave=pty.openpty()
        opts=termios.tcgetattr(self.slave);opts[3]&=~termios.ECHO;termios.tcsetattr(self.slave,termios.TCSANOW,opts)
        fcntl.ioctl(self.slave,termios.TIOCSWINSZ,struct.pack('HHHH',40,180,0,0))
        nonce=secrets.token_hex(12)
        self.pattern=re.compile(b'\x1e'+nonce.encode()+b':([0-9]+)\x1f')
        e=dict(os.environ,PS1='',PS2='',PROMPT_COMMAND="__qprev=$?; "+self.prompt_probe()+"printf '\\036"+nonce+":%d\\037' \"$__qprev\"",TERM='dumb',HISTFILE='/dev/null')
        def setup():
            os.setsid();fcntl.ioctl(self.slave,termios.TIOCSCTTY,0)
        self.proc=subprocess.Popen(['/bin/bash','--noprofile','--norc','-i'],stdin=self.slave,stdout=self.slave,stderr=self.slave,cwd=ROOT,env=e,preexec_fn=setup)
        os.close(self.slave);self.running=True;self.read_result(12,True)
        if self.running:raise RuntimeError('isolated terminal did not initialize')
    def read_result(self,timeout,hard):
        start=last=time.monotonic(); head=bytearray(); tail=bytearray(); pending=bytearray()
        total=0; checksum=hashlib.sha256(); rc=-1
        def emit(data):
            nonlocal total
            if not data:return
            checksum.update(data);total+=len(data)
            if len(head)<30000:head.extend(data[:30000-len(head)])
            tail.extend(data)
            if len(tail)>30000:del tail[:-30000]
        while True:
            remaining=(start if hard else last)+timeout-time.monotonic()
            if remaining<=0:break
            rr,_,_=select.select([self.master],[],[],min(remaining,1))
            if not rr:
                if self.proc.poll() is not None:self.running=False;rc=self.proc.returncode;break
                continue
            try:chunk=os.read(self.master,65536)
            except OSError:chunk=b''
            if not chunk:
                # The PTY can signal EOF just before waitpid publishes the final status.
                try:rc=self.proc.wait(timeout=1);self.running=False
                except subprocess.TimeoutExpired:rc=-1;self.running=True
                break
            last=time.monotonic();pending.extend(chunk)
            marker=self.pattern.search(pending)
            if marker:
                rc=int(marker[1])
                emit(pending[:marker.start()]);pending.clear()
                self.running=False;break
            # Keep enough bytes for a prompt sentinel split between two PTY reads.
            if len(pending)>96:
                emit(pending[:-96]);del pending[:-96]
        emit(pending)
        cut=total>60000
        if cut:display=bytes(head)+b'\n[... output clipped ...]\n'+bytes(tail)
        else:display=bytes(head)+bytes(tail[len(tail)-max(0,total-len(head)):])
        raw=display.decode('utf8','replace').replace('\r','').strip('\n')
        return {'content':raw,'rc':rc,'running':self.running,
                'stream':{'bytes':total,'sha256':checksum.hexdigest(),'clipped':cut}}
    def execute(self,args):
        cmd=args.get('command','');is_input=str(args.get('is_input','false')).lower()=='true'
        if self.proc.poll() is not None:
            os.close(self.master)
            self.__init__()
        if self.running and not is_input:return {'content':'A command is still running. Use is_input=true to wait or send C-c.','rc':-1}
        if is_input and self.running:
            if cmd in ('C-c','C-d','C-z'):os.write(self.master,{'C-c':b'\x03','C-d':b'\x04','C-z':b'\x1a'}[cmd])
            elif cmd:os.write(self.master,(cmd+'\n').encode())
        else:
            if is_input and not cmd:return {'content':'No command is running.','rc':0}
            enc=base64.b64encode(cmd.encode()).decode()
            payload="eval \"$(printf %s '"+enc+"' | base64 -d)\"\n"
            # Avoid the terminal driver's input-line limit for large inline edits.
            if len(payload)>3000:
                payload='source '+self.command_file(cmd)+'\n'
            os.write(self.master,payload.encode());self.running=True
        hard='timeout' in args and args.get('timeout') is not None
        t=max(1,min(1800,float(args['timeout']))) if hard else 10
        out=self.read_result(t,hard)
        if hard and self.running:
            os.write(self.master,b'\x03');follow=self.read_result(3,True)
            out={'content':out['content']+'\n[Command timed out]\n'+follow['content'],'rc':124,'running':self.running}
        elif self.running:out['content']+='\n[The command is still running.]'
        return out
def git(args,stdin=None):
    p=subprocess.run(['git','-C',str(ROOT),*args],input=stdin,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=120)
    return {'content':p.stdout,'rc':p.returncode}
def production(path):
    return bool(re.fullmatch(r'(?:django|requests|src/requests)/[\w./-]+\.py',path)) and '..' not in Path(path).parts and '/tests/' not in path
def restricted(args):
    cmd=args.get('command','').strip();line,_,rest=cmd.partition('\n');op,_,arg=line.partition(' ')
    bad={'content':'Use files, search, read, diff, or patch on tracked source, or use the file editor.','rc':2}
    if op=='files':
        v=git(['ls-files']);return {'rc':0,'content':'\n'.join(q for q in v['content'].splitlines() if arg in q)[:14000]}
    if op=='search' and 0<len(arg)<=300:
        v=git(['grep','-n','-F','--',arg]);v['content']=v['content'][:14000];return v
    if op=='read':
        z=arg.split()
        if len(z) not in (1,3) or not re.fullmatch(r'[\w./-]+',z[0]) or z[0].startswith(('/','.')) or '..' in Path(z[0]).parts:return bad
        if git(['ls-files','--error-unmatch','--',z[0]])['rc']:return bad
        a,b=(1,220) if len(z)==1 else (int(z[1]),int(z[2]))
        if not 1<=a<=b or b-a>450:return bad
        path=(ROOT/z[0]).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():return bad
        return {'rc':0,'content':'\n'.join(path.read_text(errors='replace').splitlines()[a-1:b])}
    if op=='diff':return git(['diff','--unified=2'])
    if op=='patch' and rest:
        paths=re.findall(r'^(?:--- a/|\+\+\+ b/)([^\n]+)$',rest,re.M)
        if not paths or any(not production(p) or not (ROOT/p).resolve().is_relative_to(ROOT) or git(['ls-files','--error-unmatch','--',p])['rc'] for p in set(paths)):return bad
        if any(x in rest for x in ('\nnew file mode','\ndeleted file mode','\nGIT binary patch','\nrename from','\nrename to','\n+++ /dev/null','\n--- /dev/null')):return bad
        return git(['apply','--whitespace=nowarn','-'],rest.rstrip()+'\n')
    return bad
def export(head):
    assert re.fullmatch('[a-f0-9]{40}',head)
    with tempfile.TemporaryDirectory(dir='/tmp') as t:
        e=dict(os.environ,GIT_INDEX_FILE=t+'/index');base=['git','-C',str(ROOT)]
        for args in (['read-tree',head],['add','-A'],['diff','--cached','--binary',head]):
            p=subprocess.run(base+args,env=e,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=240)
            if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-350:])
        return {'patch':p.stdout.decode('utf8','surrogateescape')}
def main():
    safe=sys.argv[1]=='static';limit=8*2**30;resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
    allowed=sorted(os.sched_getaffinity(0));slot=int(sys.argv[2])%len(allowed);os.sched_setaffinity(0,{allowed[slot],allowed[(slot+1)%len(allowed)]})
    term=None if safe else Terminal();editor=None
    print(json.dumps({'ready':True,'mode':'static' if safe else 'normal'}),flush=True)
    for line in sys.stdin:
        req=json.loads(line);op=req['op'];args=req.get('args',{})
        try:
            if op=='close':break
            if op=='export':out=export(req['head'])
            elif op=='execute_bash':
                out=restricted(args) if safe else term.execute(args)
            elif op=='str_replace_editor':
                if safe:
                    path=Path(args.get('path','')).resolve()
                    if not path.is_relative_to(ROOT) or '.git' in path.parts:raise ValueError('Use a tracked repository source path.')
                    rel=str(path.relative_to(ROOT));edit=args.get('command')!='view'
                    if (edit or path.is_file()) and git(['ls-files','--error-unmatch','--',rel])['rc']:raise ValueError('Use tracked source files.')
                    if edit and (not production(rel) or args.get('command') not in ('str_replace','insert','undo_edit')):raise ValueError('Edit existing production source.')
                with contextlib.redirect_stdout(sys.stderr):
                    if editor is None:
                        sys.path.insert(0,'/run/oh-site')
                        from openhands_aci.editor.editor import OHEditor
                        editor=OHEditor(workspace_root='/testbed')
                    ans=editor(**args)
                out={'content':getattr(ans,'output',None) or getattr(ans,'error',None) or '', 'rc':1 if getattr(ans,'error',None) else 0,'path':args.get('path','')}
            else:raise ValueError('unsupported tool')
        except (ImportError,ModuleNotFoundError) as ex:out={'infrastructure_error':'editor dependency: '+str(ex)}
        except Exception as ex:out={'content':str(ex)[:1400],'rc':1,'tool_error':True}
        print(json.dumps(out,ensure_ascii=True,separators=(',',':')),flush=True)
if __name__=='__main__':main()
