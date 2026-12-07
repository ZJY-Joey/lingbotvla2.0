export LINGBOT_CODE=/mnt/data/nas/B_zone_nas/mayukai/jiayi/lingbotvla2.0
export LINGBOT_STORAGE=/mnt/data/oss/moqi-sh-oss/mayukai/jiayi/lingbotvla2.0
source "$LINGBOT_STORAGE/envs/lingbot/bin/activate"
source /usr/local/PPU_SDK/envsetup.sh cuda
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export ALIPPU_CONFIG_PATH="$LINGBOT_CODE/environment/ppu-config"
export UMD_PLATFORM_TYPE=1 HGGC_DRIVER_CANDIDATE=UMD
export LD_LIBRARY_PATH="/usr/local/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$LINGBOT_CODE:$LINGBOT_CODE/lingbotvla/models/vla/vision_models/MoGe:$LINGBOT_CODE/lingbotvla/models/vla/vision_models/lingbot-depth"
export TMPDIR="$LINGBOT_STORAGE/cache/tmp" PIP_CACHE_DIR="$LINGBOT_STORAGE/cache/pip"
export HF_HOME="$LINGBOT_STORAGE/cache/huggingface" XDG_CACHE_HOME="$LINGBOT_STORAGE/cache"
export TORCH_HOME="$LINGBOT_STORAGE/cache/torch" TRITON_CACHE_DIR="$LINGBOT_STORAGE/cache/triton"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export QWEN3VL_PATH="$LINGBOT_CODE/checkpoints/qwen3-vl"
export LINGBOT_BASE_WEIGHTS="$LINGBOT_CODE/checkpoints/lingbot-base"
