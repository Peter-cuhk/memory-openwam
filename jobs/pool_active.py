# /// script
# dependencies = [
#   "alibabacloud-credentials==1.0.9",
#   "alibabacloud-paistudio20220112==2.5.0",
#   "alibabacloud-tea-openapi==0.4.5",
#   "python-dotenv==1.2.2",
# ]
# ///
"""Print how many of our DLC workloads are Running or Queuing in one PAI quota (all our lines together:
RMBench eval, Zeva, probes). The eval campaign uses it to keep our share of the main_5kpro child quota
under the cap the user set (6 GPUs, 2026-09-28).
  uv run pool_active.py [--quota_id quotau0c7pmspzrt] [--user_id 200245584547022500] [-v]
"""

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quota_id", default="quotau0c7pmspzrt")  # main_5kpro child quota (workspace 302297)
    ap.add_argument("--user_id", default="200245584547022500")  # yxxie, the AK in aliyun.env
    ap.add_argument("--region_id", default="cn-wulanchabu")
    ap.add_argument("--env_path", default="/mnt/cpfs/workspace/env/aliyun.env")
    ap.add_argument("-v", action="store_true", help="also list the workloads")
    args = ap.parse_args()

    # credentials must be in the environment before the SDK is imported
    from dotenv import load_dotenv
    load_dotenv(args.env_path)
    from alibabacloud_credentials.client import Client as CredClient
    from alibabacloud_paistudio20220112 import models as m
    from alibabacloud_paistudio20220112.client import Client
    from alibabacloud_tea_openapi.models import Config

    cli = Client(Config(credential=CredClient(), region_id=args.region_id,
                        endpoint=f"pai.{args.region_id}.aliyuncs.com"))
    wl = cli.list_quota_workloads(
        args.quota_id, m.ListQuotaWorkloadsRequest(page_size=100, show_own=False)).body.to_map()
    ours = [w for w in wl.get("Workloads") or []
            if w.get("UserId") == args.user_id and w.get("WorkloadType") == "dlc"
            and w.get("QuotaId") == args.quota_id and w.get("WorkloadStatus") in ("Running", "Queuing")]
    gpus = sum(int(w.get("Resource", {}).get("GPU") or 0) for w in ours)
    if args.v:
        for w in ours:
            print(f"# {w['WorkloadStatus']:8} {w['WorkloadId']} {w.get('WorkloadName')}")
    print(gpus)


if __name__ == "__main__":
    main()
