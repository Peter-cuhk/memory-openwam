# /// script
# dependencies = ["alibabacloud-credentials==1.0.9","alibabacloud-tea-openapi==0.4.5","alibabacloud-cr20181201","python-dotenv==1.2.2"]
# ///
"""Read-only: list ACR enterprise instances, repos named like ppu-training, and their tags."""
import json
from dotenv import load_dotenv
load_dotenv("/mnt/cpfs/workspace/env/aliyun.env", override=True)
from alibabacloud_credentials.client import Client as CredClient
from alibabacloud_tea_openapi.models import Config
from alibabacloud_cr20181201.client import Client as CrClient
from alibabacloud_cr20181201 import models as cm
region = "cn-wulanchabu"
c = CrClient(Config(credential=CredClient(), region_id=region, endpoint=f"cr.{region}.aliyuncs.com"))
try:
    inst = c.list_instance(cm.ListInstanceRequest(page_size=50)).body.instances or []
except Exception as e:
    print("list_instance failed:", type(e).__name__, str(e)[:200]); inst = []
for ins in inst:
    print("instance", ins.instance_id, ins.instance_name, getattr(ins, "instance_status", None))
    try:
        eps = c.list_instance_endpoint(cm.ListInstanceEndpointRequest(instance_id=ins.instance_id))
        print("  endpoints:", json.dumps([{"type": e.endpoint_type, "domains": [d.domain for d in (e.domains or [])]} for e in (eps.body.endpoints or [])]))
    except Exception as e:
        print("  endpoints failed:", type(e).__name__, str(e)[:120])
    try:
        page = 1
        while True:
            r = c.list_repository(cm.ListRepositoryRequest(instance_id=ins.instance_id, page_size=100, page_no=page))
            repos = r.body.repositories or []
            for rp in repos:
                if "ppu" in rp.repo_name.lower() or "train" in rp.repo_name.lower():
                    print("  repo", rp.repo_namespace_name + "/" + rp.repo_name, rp.repo_id)
                    if "ppu-training" in rp.repo_name:
                        t = c.list_repo_tag(cm.ListRepoTagRequest(instance_id=ins.instance_id, repo_id=rp.repo_id, page_size=100))
                        for tag in (t.body.images or []):
                            print("     tag", tag.tag, tag.image_size, tag.image_update)
            if len(repos) < 100: break
            page += 1
    except Exception as e:
        print("  list_repository failed:", type(e).__name__, str(e)[:160])
