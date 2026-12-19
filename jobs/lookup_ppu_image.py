# /// script
# dependencies = [
#   "alibabacloud-credentials==1.0.9",
#   "alibabacloud-tea-openapi==0.4.5",
#   "alibabacloud-pai-dsw20220101",
#   "alibabacloud-aiworkspace20210204",
#   "python-dotenv==1.2.2",
# ]
# ///
"""Read-only: DSW instances (all accessible) and PPU images. Prints ids/urls only."""
import json, os
from dotenv import load_dotenv
load_dotenv("/mnt/cpfs/workspace/env/aliyun.env", override=True)
from alibabacloud_credentials.client import Client as CredClient
from alibabacloud_tea_openapi.models import Config
region = "cn-wulanchabu"
def cfg(endpoint): return Config(credential=CredClient(), region_id=region, endpoint=endpoint)

print("=== DSW instances (no workspace filter) ===")
try:
    from alibabacloud_pai_dsw20220101.client import Client as DswClient
    from alibabacloud_pai_dsw20220101 import models as dm
    c = DswClient(cfg(f"pai-dsw.{region}.aliyuncs.com"))
    for kw in ({}, {"workspace_id": "300724"}, {"instance_name": "yxxie"}):
        try:
            r = c.list_instances(dm.ListInstancesRequest(page_size=100, **kw))
            print("filter", kw, "count", r.body.total_count)
            for ins in (r.body.instances or []):
                print(json.dumps({"instance_id": ins.instance_id, "name": ins.instance_name, "status": ins.status,
                                  "workspace": getattr(ins, "workspace_id", None), "image_url": ins.image_url,
                                  "resource_id": getattr(ins, "resource_id", None),
                                  "ecs_spec": getattr(ins, "ecs_spec", None)}, ensure_ascii=False))
        except Exception as e:
            print("list_instances", kw, "failed:", type(e).__name__, str(e)[:200])
except Exception as e:
    print("dsw failed:", type(e).__name__, str(e)[:200])

print("=== images visible to workspace 300724 (aiworkspace ListImages) ===")
try:
    from alibabacloud_aiworkspace20210204.client import Client as WsClient
    from alibabacloud_aiworkspace20210204 import models as wm
    c = WsClient(cfg(f"aiworkspace.{region}.aliyuncs.com"))
    for labels in (None, "system.supported.dlc=true", "system.supported.dsw=true"):
        try:
            req = wm.ListImagesRequest(workspace_id="300724", page_size=100)
            if labels: req.labels = labels
            r = c.list_images(req)
            print("labels", labels, "count", r.body.total_count)
            for im in (r.body.images or []):
                url = im.image_uri
                if "ppu" in (url or "").lower() or "ppu" in (im.name or "").lower():
                    print(json.dumps({"name": im.name, "image_uri": url, "id": im.image_id,
                                      "labels": [(l.key, l.value) for l in (im.labels or [])][:6]}, ensure_ascii=False))
        except Exception as e:
            print("list_images", labels, "failed:", type(e).__name__, str(e)[:200])
except Exception as e:
    print("images failed:", type(e).__name__, str(e)[:200])
