"""Verify imports, processor, PPU matmul and the complete pretrained policy."""
import json
import os
from pathlib import Path
import time

import torch
from accelerate import init_empty_weights
import transformers
import yaml
from safetensors.torch import load_file
from transformers import AutoConfig, AutoProcessor
from lingbotvla.models.vla.lingbot_vla.configuration_lingbot_vla import LingbotVLAV2Config
from lingbotvla.models.vla.lingbot_vla.modeling_lingbot_vla_v2 import LingbotVlaV2Policy
from lingbotvla.models.vla.lingbot_vla.qwen3vl_in_vla import apply_lingbot_qwen3_vl_patch

root=Path(os.environ["LINGBOT_CODE"])
storage=Path(os.environ["LINGBOT_STORAGE"])
base=root/"checkpoints/lingbot-base"
qwen=root/"checkpoints/qwen3-vl"
start=time.monotonic()
report={"torch":torch.__version__,"transformers":transformers.__version__,"device":torch.cuda.get_device_name(0)}
print(report,flush=True)
x=torch.randn(32,32,device="cuda",requires_grad=True)
x.square().mean().backward()
assert torch.isfinite(x.grad).all()
processor=AutoProcessor.from_pretrained(qwen,local_files_only=True)
assert processor.tokenizer("Place the vegetable in the basket.")["input_ids"]
apply_lingbot_qwen3_vl_patch()
spec=yaml.safe_load((root/"configs/vla/real_robot/real_robot.yaml").read_text())
kwargs={**spec["model"],**spec["train"]}
kwargs.update(tokenizer_path=str(qwen),attention_implementation="eager",use_compile=False)
config=LingbotVLAV2Config(**kwargs)
for key,value in kwargs.items():
    if not hasattr(config,key):setattr(config,key,value)
# Same Qwen configuration merge as the official deployment entry.
qcfg=AutoConfig.from_pretrained(qwen)
for key,value in qcfg.text_config.to_dict().items():
    if key in {"hidden_size","intermediate_size","num_hidden_layers","num_attention_heads","num_key_value_heads","rms_norm_eps","rope_theta","vocab_size","max_position_embeddings","hidden_act","tie_word_embeddings"}:
        setattr(config,key,value)
config.vision_config=qcfg.vision_config
print("constructing policy on meta",flush=True)
with init_empty_weights(include_buffers=False):
    model=LingbotVlaV2Policy(config,eval=True)
index=json.loads((base/"model.safetensors.index.json").read_text())["weight_map"]
state=model.state_dict()
assert set(index)==set(state),{"missing":list(set(state)-set(index))[:10],"extra":list(set(index)-set(state))[:10]}
for shard in sorted(set(index.values())):
    tensors=load_file(base/shard,device="cpu")
    for name,value in tensors.items():
        assert state[name].shape==value.shape,(name,state[name].shape,value.shape)
    model.load_state_dict(tensors,strict=False,assign=True)
    print("loaded",shard,flush=True)
assert not any(p.is_meta for p in model.parameters())
model=model.to(dtype=torch.bfloat16,device="cuda").eval()
torch.cuda.synchronize()
assert all(torch.isfinite(p).all().item() for p in model.parameters())
report.update(state="passed",tensor_count=len(index),parameters=sum(p.numel() for p in model.parameters()),peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start,scope="strict full checkpoint keys/shapes, finite BF16 PPU weights, processor and basic backward")
(storage/"reports/environment.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report),flush=True)
