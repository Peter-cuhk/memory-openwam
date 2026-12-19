# /// script
# dependencies = [
#   "alibabacloud-credentials==1.0.9",
#   "alibabacloud-tea-openapi==0.4.5",
#   "alibabacloud-pai-dsw20220101",
#   "alibabacloud-aiworkspace20210204",
#   "python-dotenv==1.2.2",
# ]
# ///
import json, os
from dotenv import load_dotenv
load_dotenv("/mnt/cpfs/workspace/env/aliyun.env", override=True)
from alibabacloud_credentials.client import Client as CredClient
from alibabacloud_tea_openapi.models import Config
region = "cn-wulanchabu"
def cfg(endpoint): return Config(credential=CredClient(), region_id=region, endpoint=endpoint)
from alibabacloud_aiworkspace20210204.client import Client as WsClient
from alibabacloud_aiworkspace20210204 import models as wm
from alibabacloud_pai_dsw20220101.client import Client as DswClient
from alibabacloud_pai_dsw20220101 import models as dm
ws_ids = ["300724", "269570", "286701", "293248"]
try:
    c = WsClient(cfg(f"aiworkspace.{region}.aliyuncs.com"))
    r = c.list_workspaces(wm.ListWorkspacesRequest(page_size=50))
    for w in (r.body.workspaces or []):
        print("workspace", w.workspace_id, w.workspace_name, getattr(w, "status", None))
        if w.workspace_id not in ws_ids: ws_ids.append(w.workspace_id)
except Exception as e:
    print("list_workspaces failed:", type(e).__name__, str(e)[:200])
d = DswClient(cfg(f"pai-dsw.{region}.aliyuncs.com"))
for ws in ws_ids:
    try:
        r = d.list_instances(dm.ListInstancesRequest(workspace_id=ws, page_size=100))
        n = r.body.total_count
        print("dsw instances in", ws, ":", n)
        for ins in (r.body.instances or []):
            print(json.dumps({"instance_id": ins.instance_id, "name": ins.instance_name, "status": ins.status,
                              "image_url": ins.image_url, "resource_id": getattr(ins, "resource_id", None),
                              "ecs_spec": getattr(ins, "ecs_spec", None),
                              "datasets": [(x.dataset_id, x.mount_path) for x in (ins.datasets or [])][:6]}, ensure_ascii=False))
    except Exception as e:
        print("list_instances", ws, "failed:", type(e).__name__, str(e)[:160])
