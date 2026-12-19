# /// script
# dependencies = ["alibabacloud-credentials==1.0.9","alibabacloud-tea-openapi==0.4.5","alibabacloud-aiworkspace20210204","python-dotenv==1.2.2"]
# ///
from dotenv import load_dotenv
load_dotenv("/mnt/cpfs/workspace/env/aliyun.env", override=True)
from alibabacloud_credentials.client import Client as CredClient
from alibabacloud_tea_openapi.models import Config
from alibabacloud_aiworkspace20210204.client import Client as WsClient
from alibabacloud_aiworkspace20210204 import models as wm
region = "cn-wulanchabu"
c = WsClient(Config(credential=CredClient(), region_id=region, endpoint=f"aiworkspace.{region}.aliyuncs.com"))
seen = set()
for kw in ({"query": "ppu-training"}, {"labels": "system.supported.dlc=true", "query": "ppu-training"}, {"labels": "system.supported.dlc=true", "query": "ppu"}):
    for page in (1, 2, 3):
        r = c.list_images(wm.ListImagesRequest(page_size=100, page_number=page, **kw))
        for im in (r.body.images or []):
            u = im.image_uri or ""
            if "ppu-training" in u and u not in seen:
                seen.add(u)
                labels = {l.key: l.value for l in (im.labels or [])}
                print(u, "| dlc:", labels.get("system.supported.dlc"), "| dsw:", labels.get("system.supported.dsw"), "| accel:", labels.get("system.accelerator.type") or labels.get("system.chip_type"))
        if not r.body.images or len(r.body.images) < 100:
            break
print("total ppu-training images:", len(seen))
