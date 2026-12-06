import sys
from grade500 import *
from native_paths import trialpath
arm,n,i=sys.argv[1:];assert n==TASK['instance_id'] and arm in 'ABC' and 1<=int(i)<=4
p=trialpath(n,arm,int(i));assert (SITE/'fresh_controls.json').is_file()
assert read(p/'generation.json')['parser_revision']=='native-qwen3-v2'
result=validate_round(p)
assert result['official']['patch_sha256']==sha(p/'model.patch')==read(p/'generation.json')['patch_sha256']
