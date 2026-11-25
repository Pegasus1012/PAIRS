"""Report evidence, not inferred remote liveness."""
import json,time
from common import ROOT,read_json,write_json

def main():
 results={}
 for p in sorted((ROOT/'configs').glob('*.json')):
  task=p.stem;d=ROOT/'results'/task/'development';b=ROOT/'base_training'/task
  report={'task':task,'configuration':str(p),'remote_process_verified':False}
  for name,file in [('development',d/'status.json'),('capacity',d/'capacity_gate.json'),('nominal_training',b/'status.json')]:
   if file.exists():report[name]=read_json(file)
  if 'development' not in report:report['development']={'status':'not_started'}
  cp=ROOT/'assets'/read_json(p)['checkpoint'] if read_json(p).get('checkpoint') else None
  report['checkpoint_present']=bool(cp and cp.exists());results[task]=report
 write_json(ROOT/'DEVELOPMENT_STATUS.json',{'checked_unix':time.time(),'evidence':'shared artifacts only; no remote process-liveness verification','tasks':results})
 print(json.dumps({k:v['development'] for k,v in results.items()},indent=2))
if __name__=='__main__':main()
