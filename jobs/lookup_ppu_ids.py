# /// script
# dependencies = [
#   "alibabacloud-credentials==1.0.9",
#   "alibabacloud-tea-openapi==0.4.5",
#   "alibabacloud-pai-dsw20220101",
#   "alibabacloud-aiworkspace20210204",
#   "alibabacloud-paistudio20220112==2.5.0",
#   "python-dotenv==1.2.2",
# ]
# ///
"""Read-only lookups for the main_ppu workspace: DSW instances (image / datasets / resource),
datasets and quotas. Prints ids only, never credentials."""
import json, os, sys
from dotenv import load_dotenv
load_dotenv("/mnt/cpfs/workspace/env/aliyun.env", override=True)
assert os.environ.get("ALIBABA_CLOUD_ACCESS_KEY_ID") and os.environ.get("ALIBABA_CLOUD_ACCESS_KEY_SECRET"), "missing creds"
from alibabacloud_credentials.client import Client as CredClient
from alibabacloud_tea_openapi.models import Config
region = "cn-wulanchabu"
ws = sys.argv[1] if len(sys.argv) > 1 else "300724"

def cfg(endpoint):
    return Config(credential=CredClient(), region_id=region, endpoint=endpoint)

print("=== DSW instances in workspace", ws, "===")
try:
    from alibabacloud_pai_dsw20220101.client import Client as DswClient
    from alibabacloud_pai_dsw20220101 import models as dm
    c = DswClient(cfg(f"pai-dsw.{region}.aliyuncs.com"))
    r = c.list_instances(dm.ListInstancesRequest(workspace_id=ws, page_size=50))
    for ins in (r.body.instances or []):
        print(json.dumps({
            "instance_id": ins.instance_id, "name": ins.instance_name, "status": ins.status,
            "image_url": ins.image_url, "image_id": getattr(ins, "image_id", None),
            "resource_id": getattr(ins, "resource_id", None), "resource_name": getattr(ins, "resource_name", None),
            "ecs_spec": getattr(ins, "ecs_spec", None),
            "accelerator": getattr(ins, "accelerator_type", None),
            "datasets": [{"dataset_id": d.dataset_id, "mount_path": d.mount_path} for d in (ins.datasets or [])],
        }, ensure_ascii=False))
except Exception as e:
    print("dsw lookup failed:", type(e).__name__, str(e)[:300])

print("=== datasets in workspace", ws, "===")
try:
    from alibabacloud_aiworkspace20210204.client import Client as WsClient
    from alibabacloud_aiworkspace20210204 import models as wm
    c = WsClient(cfg(f"aiworkspace.{region}.aliyuncs.com"))
    r = c.list_datasets(wm.ListDatasetsRequest(workspace_id=ws, page_size=100))
    for d in (r.body.datasets or []):
        print(json.dumps({"dataset_id": d.dataset_id, "name": d.name, "type": d.data_source_type, "uri": d.uri,
                          "mount": getattr(d, "mount_path", None), "owner": getattr(d, "owner_id", None)}, ensure_ascii=False))
except Exception as e:
    print("dataset lookup failed:", type(e).__name__, str(e)[:300])

print("=== quotas ===")
try:
    from alibabacloud_paistudio20220112.client import Client as StudioClient
    from alibabacloud_paistudio20220112 import models as sm
    c = StudioClient(cfg(f"pai.{region}.aliyuncs.com"))
    req = sm.ListQuotasRequest(page_size=100)
    if hasattr(req, "workspace_ids"):
        req.workspace_ids = ws
    r = c.list_quotas(req)
    for q in (r.body.quotas or []):
        print(json.dumps({"quota_id": q.quota_id, "name": q.quota_name, "status": getattr(q, "status", None),
                          "type": getattr(q, "quota_type", None), "resource_type": getattr(q, "resource_type", None),
                          "workspaces": getattr(q, "workspace_ids", None)}, ensure_ascii=False))
except Exception as e:
    print("quota lookup failed:", type(e).__name__, str(e)[:300])
