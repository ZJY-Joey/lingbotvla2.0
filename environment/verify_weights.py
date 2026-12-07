from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
base=Path("/mnt/data/oss/moqi-sh-oss/mayukai/jiayi")
def verify(name):
    report=json.loads((base/f"vla/reports/weights/download-{name}.json").read_text())
    assert report["state"]=="verified"
    for entry in report["files"]:
        path=base/"vla/weights"/name/entry["path"]
        h=hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda:f.read(8*1024*1024),b""):h.update(block)
        assert h.hexdigest()==entry["sha256"],str(path)
    print("VERIFIED",name,len(report["files"]),flush=True)
    return {"name":name,"revision":report.get("revision"),"files":len(report["files"]),"state":"verified"}
with ThreadPoolExecutor(3) as pool:
    result=list(pool.map(verify,["lingbot-base","qwen3-vl","moge2"]))
(base/"lingbotvla2.0/reports/weights.json").write_text(json.dumps(result,indent=2)+"\n")
