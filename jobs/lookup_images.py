# /// script
# dependencies = ["alibabacloud-credentials==1.0.9","alibabacloud-tea-openapi==0.4.5","alibabacloud-aiworkspace20210204","python-dotenv==1.2.2"]
# ///
import json
from dotenv import load_dotenv
load_dotenv("/mnt/cpfs/workspace/env/aliyun.env", override=True)
from alibabacloud_credentials.client import Client as CredClient
from alibabacloud_tea_openapi.models import Config
from alibabacloud_aiworkspace20210204.client import Client as WsClient
from alibabacloud_aiworkspace20210204 import models as wm
region = "cn-wulanchabu"
c = WsClient(Config(credential=CredClient(), region_id=region, endpoint=f"aiworkspace.{region}.aliyuncs.com"))
for kw in ({"query": "ppu-training"}, {"labels": "system.origin=PAI"}, {"labels": "system.official=true"}, {"labels": "system.chip_type=PPU"}, {"labels": "system.supported.dlc=true", "query": "ppu"}):
    try:
        r = c.list_images(wm.ListImagesRequest(page_size=100, **kw))
        hits = [im for im in (r.body.images or []) if "ppu" in ((im.image_uri or "") + (im.name or "")).lower()]
        print("filter", kw, "total", r.body.total_count, "ppu hits", len(hits))
        for im in hits[:15]:
            print("  ", im.image_uri)
    except Exception as e:
        print("filter", kw, "failed:", type(e).__name__, str(e)[:160])
