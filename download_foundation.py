import os, sys, time
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
for k in ("HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","http_proxy","https_proxy","all_proxy"):
    os.environ.pop(k, None)
from huggingface_hub import snapshot_download
target = "/mnt/cpfs/shared/models/base/OpenWAM-Alpha-Pretrain-Foundation-Model"
t0 = time.time()
path = snapshot_download(
    repo_id="OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model",
    local_dir=target,
    max_workers=8,
)
print("DONE", path, f"{time.time()-t0:.0f}s", flush=True)
