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
seen = {}
for kw in ({"query": "ppu"}, {"labels": "system.supported.dlc=true", "query": "ppu"}, {"labels": "system.supported.dsw=true", "query": "ppu"}, {"query": "ray2.55.1"}, {"query": "sglang"}, {"query": "pytorch2.6.0"}):
    for page in (1, 2, 3, 4):
        try:
            r = c.list_images(wm.ListImagesRequest(page_size=100, page_number=page, **kw))
        except Exception as e:
            print("failed", kw, str(e)[:120]); break
        for im in (r.body.images or []):
            u = im.image_uri or ""
            if u not in seen:
                seen[u] = {l.key: l.value for l in (im.labels or [])}
        if not r.body.images or len(r.body.images) < 100:
            break
ppu = sorted(u for u in seen if "ppu" in u.lower() or "2.55.1" in u or "sglang" in u)
print("distinct image uris seen:", len(seen), "| ppu/ray/sglang-related:", len(ppu))
for u in ppu:
    lab = seen[u]
    print(u, "| dlc:", lab.get("system.supported.dlc"), "| dsw:", lab.get("system.supported.dsw"))
