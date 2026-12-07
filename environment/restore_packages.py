"""Recover pinned Python dependencies into a new PPU-compatible overlay."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import tarfile

base=Path("/mnt/data/oss/moqi-sh-oss/mayukai/jiayi")
archive=base/"vla/environment-archives/20261106/lingbot.tar.gz"
manifest=json.loads(archive.with_name("lingbot.manifest.json").read_text())["members"]
dest=base/"lingbotvla2.0/envs/lingbot/lib/python3.12/site-packages"
prefix="envs/lingbot/lib/python3.12/site-packages/"
# Preserve the vendor Torch, CUDA, FlashAttention and Triton stack.
exclude=("torch", "torchgen", "functorch", "torchvision", "torchaudio", "torchcodec", "triton", "nvidia", "flash_attn",
         "pip", "setuptools", "_distutils_hack", "pkg_resources", "__editable__", "_virtualenv")
def write(item):
    path,data,digest=item
    assert hashlib.sha256(data).hexdigest()==digest, str(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()==data:return
        path.unlink()
    path.write_bytes(data)
count=0
with tarfile.open(archive,"r|gz") as tf, cf.ThreadPoolExecutor(24) as pool:
    batch=[]
    for member in tf:
        if not member.isfile() or not member.name.startswith(prefix):continue
        rel=member.name[len(prefix):]
        part=rel.split("/")[0]
        if any(part==s or part.startswith(s+"-") or part.startswith(s+"_") or part.startswith(s+".") for s in exclude):continue
        if "__pycache__" in rel or part.endswith(".pth"):continue
        data=tf.extractfile(member).read()
        batch.append((dest/rel,data,manifest[member.name]["sha256"]))
        count+=1
        if len(batch)==128:
            list(pool.map(write,batch)); batch=[]
            if count%2048==0:print("restored",count,flush=True)
    list(pool.map(write,batch))
print("COMPLETE",count,flush=True)
