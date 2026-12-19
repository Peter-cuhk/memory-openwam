# /// script
# dependencies = ["alibabacloud-credentials==1.0.9","alibabacloud-tea-openapi==0.4.5","alibabacloud-cr20181201","python-dotenv==1.2.2"]
# ///
from dotenv import load_dotenv
load_dotenv("/mnt/cpfs/workspace/env/aliyun.env", override=True)
from alibabacloud_credentials.client import Client as CredClient
from alibabacloud_tea_openapi.models import Config
from alibabacloud_cr20181201.client import Client as CrClient
from alibabacloud_cr20181201 import models as cm
region = "cn-wulanchabu"
c = CrClient(Config(credential=CredClient(), region_id=region, endpoint=f"cr.{region}.aliyuncs.com"))
iid = "cri-3im8wofksxq937qh"
try:
    ns = c.list_namespace(cm.ListNamespaceRequest(instance_id=iid, page_size=100)).body.namespaces or []
    print("namespaces:", [n.namespace_name for n in ns])
except Exception as e:
    print("list_namespace failed:", type(e).__name__, str(e)[:160])
page, total = 1, 0
while True:
    r = c.list_repository(cm.ListRepositoryRequest(instance_id=iid, page_size=100, page_no=page))
    repos = r.body.repositories or []
    for rp in repos:
        total += 1
        print("repo", rp.repo_namespace_name + "/" + rp.repo_name)
    if len(repos) < 100: break
    page += 1
print("total repos", total, "(TotalCount", r.body.total_count, ")")
