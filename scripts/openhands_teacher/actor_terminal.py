"""Persistent PTY used by the OpenHands Bash tool."""
import base64
import fcntl
import hashlib
import os
import pty
import re
import secrets
import select
import struct
import subprocess
import tempfile
import termios
import time


class Terminal:
    def prompt_probe(self):
        return ""
    def command_file(self, cmd):
        with tempfile.NamedTemporaryFile(mode="w",dir="/tmp",prefix="ohcmd_",delete=False) as script:
            script.write(cmd)
            return script.name
    def __init__(self, workdir):
        self.workdir = workdir
        self.master,self.slave=pty.openpty()
        opts=termios.tcgetattr(self.slave);opts[3]&=~termios.ECHO;termios.tcsetattr(self.slave,termios.TCSANOW,opts)
        fcntl.ioctl(self.slave,termios.TIOCSWINSZ,struct.pack('HHHH',40,180,0,0))
        nonce=secrets.token_hex(12)
        self.pattern=re.compile(b'\x1e'+nonce.encode()+b':([0-9]+)\x1f')
        e=dict(os.environ,PS1='',PS2='',PROMPT_COMMAND="__qprev=$?; "+self.prompt_probe()+"printf '\\036"+nonce+":%d\\037' \"$__qprev\"",TERM='dumb',HISTFILE='/dev/null')
        def setup():
            os.setsid();fcntl.ioctl(self.slave,termios.TIOCSCTTY,0)
        self.proc=subprocess.Popen(['/bin/bash','--noprofile','--norc','-i'],stdin=self.slave,stdout=self.slave,stderr=self.slave,cwd=self.workdir,env=e,preexec_fn=setup)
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
            self.__init__(self.workdir)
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
