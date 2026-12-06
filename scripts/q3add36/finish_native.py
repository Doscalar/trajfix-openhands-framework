import subprocess,sys
from common500 import *
from native_paths import trialpath
rt=STUDY/'runtime';ids=read(STUDY/'data/eval100.json')['ids']
while not any((rt/n).exists() for n in ('stop','complete.json')):
    if all((trialpath(n,a,j)/'outcome.json').exists() for n in ids for a in 'ABC' for j in range(1,5)):
        subprocess.run([sys.executable,str(ROOT/'scripts/q3add36/report_native.py')],check=True);break
    time.sleep(15)
