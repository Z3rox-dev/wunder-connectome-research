from pathlib import Path
import os,json,hashlib,stat,subprocess,datetime,importlib.metadata as md
import xmlrpc.client
from supervisor.xmlrpc import SupervisorTransport
ROOT=Path('/workspace/cx_lit_dae_nov09_env');OUT=ROOT/'provenance'
transport=SupervisorTransport(None,None,'unix://'+str(ROOT/'supervisor/supervisor.sock'))
server=xmlrpc.client.ServerProxy('http://localhost',transport=transport)
state=server.supervisor.getState();processes=server.supervisor.getAllProcessInfo()
assert state['statename']=='RUNNING' and processes==[],(state,processes)
assert stat.S_IMODE((ROOT/'supervisor/supervisor.sock').stat().st_mode)==0o600
v=json.loads((OUT/'verified_environment.json').read_text());assert v['status']=='PASS'
files=['clone_manifest.json','verified_environment.json','verify_clone.py','install_supervisor.sh','supervisord.conf','supervisor-4.3.0-py2.py3-none-any.whl']
fs=os.statvfs('/workspace');result={'status':'PASS','verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'remote_instance_id':57067954,'remote_label':'wnn-ours','prefix':str(ROOT),'interpreter':str(ROOT/'bin/python'),'packages':v['packages'],'supervisor_version':md.version('supervisor'),'supervisor_state':state,'supervisor_programs':processes,'supervisor_pid':server.supervisor.getPID(),'socket_mode':'0600','workspace_free_bytes':fs.f_bavail*fs.f_frsize,'gpu_driver_query':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used','--format=csv,noheader'],text=True).strip(),'gpu_process_query':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip(),'artifacts':{name:hashlib.sha256((OUT/name).read_bytes()).hexdigest()for name in files},'scope':'No training, CUDA tensor or GPU smoke; supervisor has no programs. Existing /workspace/cx and driver were not modified.'}
(OUT/'setup_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
