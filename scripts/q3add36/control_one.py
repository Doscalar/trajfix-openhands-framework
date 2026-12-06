from grade500 import *
import json
folder=SITE/os.environ.get('Q3_CONTROL_SUBDIR','controls_recheck');folder.mkdir(exist_ok=True)
with cf.ThreadPoolExecutor(2) as ex:
    gold,empty=list(ex.map(lambda pair:grade(folder/pair[0],pair[1],pair[0]),[('gold',CANON['patch']),('noop','')]))
supp_gold=supplemental_pass(gold);supp_empty=supplemental_pass(empty)
assert gold['resolved'] and supp_gold['passed']
if (SITE/'coverage_amendment.json').exists():assert supp_empty['required'] and not supp_empty['passed']
else:assert not empty['resolved']
atomic(SITE/'fresh_controls.json',{'gold_report':gold['report'],'noop_report':empty['report'],'official_gold':gold['resolved'],'official_noop':empty['resolved'],'target_of_published_test_patch_gold':supp_gold,'target_of_published_test_patch_noop':supp_empty,'local_httpbin':(STUDY/'runtime/requests_fixture'/TASK['instance_id']).is_dir()})
