# /// script
# dependencies = ["alibabacloud-credentials==1.0.9","alibabacloud-tea-openapi==0.4.5","alibabacloud-cr20181201","python-dotenv==1.2.2"]
# ///
from dotenv import load_dotenv
load_dotenv("/mnt/cpfs/workspace/env/aliyun.env", override=True)
from alibabacloud_credentials.client import Client as CredClient
from alibabacloud_tea_openapi.models import Config
from alibabacloud_cr20181201.client import Client as CrClient
from alibabacloud_cr20181201 import models as cm
region = "cn-wulanchabu"; iid = "cri-3im8wofksxq937qh"
c = CrClient(Config(credential=CredClient(), region_id=region, endpoint=f"cr.{region}.aliyuncs.com"))
repos = c.list_repository(cm.ListRepositoryRequest(instance_id=iid, page_size=100)).body.repositories or []
for rp in repos:
    if rp.repo_name in ("mmld", "baseline", "test"):
        t = c.list_repo_tag(cm.ListRepoTagRequest(instance_id=iid, repo_id=rp.repo_id, page_size=100))
        for tag in (t.body.images or []):
            print(f"ai-repo/{rp.repo_name}:{tag.tag}  size={int(tag.image_size or 0)/2**30:.1f}GiB  updated={tag.image_update}")
