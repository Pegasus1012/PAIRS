"""CPU screening then independent confirmation and dev-only five-arm pipeline."""
import concurrent.futures,os,subprocess,sys,time
from common import ROOT,read_json,write_json
TASKS=['drawer-open-v2','button-press-v2']
def call(task,script,args):
 with (ROOT/'logs'/f'{task}_{script}.log').open('a') as f:
  cmd=[sys.executable,'-u',str(ROOT/'code'/script),*args];r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
 return {'task':task,'stage':script,'returncode':r.returncode}
def main():
 write_json(ROOT/'local_status.json',{'status':'screening','pid':os.getpid(),'started_unix':time.time()})
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:screen=list(ex.map(lambda t:call(t,'screen_harder.py',[t]),TASKS))
 if any(x['returncode'] for x in screen):write_json(ROOT/'local_status.json',{'status':'screen_failed','results':screen});return
 s=call('selection','screen_harder.py',['select'])
 if s['returncode']:write_json(ROOT/'local_status.json',{'status':'selection_failed','results':[s]});return
 selected=read_json(ROOT/'manifests/selection.json')['chosen_severity'];write_json(ROOT/'local_status.json',{'status':'confirming','selected':selected,'pid':os.getpid()})
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:confirmation=list(ex.map(lambda t:call(t,'run_task.py',[t,'--stage','development']),[t for t,s in selected.items() if s is not None]))
 write_json(ROOT/'local_status.json',{'status':'finished','screen':screen,'confirmation':confirmation,'selection':selected,'formal_evaluations':0,'finished_unix':time.time()})
if __name__=='__main__':main()
