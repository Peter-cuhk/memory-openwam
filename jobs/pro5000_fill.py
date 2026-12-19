# /// script
# dependencies = [
#   "alibabacloud-credentials==1.0.9",
#   "alibabacloud-paistudio20220112==2.5.0",
#   "alibabacloud-tea-openapi==0.4.5",
#   "python-dotenv==1.2.2",
# ]
# ///
"""Fill free Pro5000 cards with RMBench eval shards, one at a time, never queueing (user rule 2026-09-30:
"有空余的卡你就去评，不要排队，不跟别人抢").

Every POLL seconds:
  * a job of ours that sits in the queue longer than QUEUE_MAX_S is stopped and its item goes back to the list;
  * a job of ours stopped by somebody else (ops) -> write PAUSE and stop submitting (a human decides);
  * a new item is submitted only if the main_5kpro child quota has >= 1 free GPU and enough free CPU / memory,
    some node has a free GPU plus NEED_CPU + CPU_MARGIN cores and NEED_MEM_GI GiB unrequested, nobody (anyone) is
    queued there, we hold < CAP GPUs there, and our previous submission is already running.
    (2026-09-30: the quota showed 8 free GPUs but CPU was the limit -- a 200-core 0-GPU DSW sat on the node with the
    free cards, 23 cores left, and our 16-core pod stayed "resource limit or resource fragment" in the queue.)

Queue file (read every loop, so it can be edited while this runs), one item per line, first eligible line wins:
    <run_tag> <ckpt_dir> <ckpt_name> <qpos|ee> <task> <shard> <eps> [ready_file]
or an expert-cache fill (rmbench_expert_cache.sh, no policy / no rendering, a smaller 8-core pod; 2026-10-02, so the
remaining shards can be evaluated on main_ppu, which cannot run cuRobo):
    <tag> - - cache <task> <k0-k1> <eps>
An item is eligible once <ckpt_dir>/<ckpt_name> (and ready_file, if given) exist. On first use the checkpoint dir
is hard-linked into outputs/rmbench/eval_hold/<run_tag>/ (keep_last_k rotation cannot delete it under us).
Ledger (append-only JSON lines): pro5000_fill_ledger.jsonl. Items whose latest job Succeeded are done; Evicted
items are retried up to MAX_EVICT times; other failures are not retried (see the ledger) and 2 in a row -> PAUSE.

    nohup /mnt/cpfs/workspace/tools/uv run -q pro5000_fill.py >> pro5000_fill.log 2>&1 &
"""

import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUEUE = HERE / "pro5000_fill_queue.txt"
LEDGER = HERE / "pro5000_fill_ledger.jsonl"
PAUSE = HERE / "pro5000_fill.PAUSE"
HOLD = Path("/mnt/cpfs/workspace/memory-openwam/outputs/rmbench/eval_hold")
SKILL = "/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py"
UV = "/mnt/cpfs/workspace/tools/uv"
DLC_ENV = ["--env_path", "/mnt/cpfs/workspace/env/aliyun.env", "--region_id", "cn-wulanchabu"]
CONFIG = str(HERE / "eval-rmbench-5kpro-main.yaml")
QUOTA = "quotau0c7pmspzrt"  # main_5kpro child quota, workspace 302297
OUR_UID = "200245584547022500"
QPOS_CFG = "/mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench/policy_config_rmbench_qpos.yml"
POLL = int(os.environ.get("POLL", "60"))
QUEUE_MAX_S = int(os.environ.get("QUEUE_MAX_S", "600"))
CAP = int(os.environ.get("CAP", "6"))
MAX_EVICT = int(os.environ.get("MAX_EVICT", "2"))
NEED_CPU, NEED_MEM_GI = 16, 128  # eval-rmbench-5kpro-main.yaml pod size
CACHE_CPU, CACHE_MEM_GI = 8, 64  # expert-cache fill pod
HOLD_MAX_S = int(os.environ.get("HOLD_MAX_S", "7200"))  # after a withdrawal: wait for one of ours to finish, at most this
CPU_MARGIN = int(os.environ.get("CPU_MARGIN", "16"))  # 23 "free" cores on a node fit neither a 16- (09-30) nor an 8-core pod (10-02)


def log(msg: str) -> None:
    print(f"[fill] {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


def ledger_add(**rec) -> None:
    rec["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def ledger_state() -> dict:
    """key -> {"job", "submit_ts", "final", "reason", "evictions"} for the latest job of each item."""
    st: dict = {}
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            r = json.loads(line)
            s = st.setdefault(r["key"], {"evictions": 0})
            if r["ev"] == "submit":
                s.update(job=r["job"], submit_ts=r["ts"], final=None, reason="")
            elif r["ev"] == "final" and s.get("job") == r["job"]:
                s.update(final=r["status"], reason=r.get("reason", ""))
                if r.get("evicted"):
                    s["evictions"] += 1
    return st


def dlc(*args: str) -> dict:
    out = subprocess.run([UV, "run", "-q", SKILL, *args, *DLC_ENV], capture_output=True, text=True, timeout=180).stdout
    i = out.find("{")
    return json.JSONDecoder().raw_decode(out[i:])[0] if i >= 0 else {}  # stop/submit may print more after the JSON


def gib(x) -> float:
    x = str(x or "0")
    for suf, f in (("Gi", 1.0), ("Mi", 1 / 1024), ("Ki", 1 / 1024 ** 2), ("Ti", 1024.0)):
        if x.endswith(suf):
            return float(x[: -len(suf)]) * f
    return float(x) / 1024 ** 3


def quota_view(cli, m) -> tuple:
    q = cli.get_quota(QUOTA, m.GetQuotaRequest()).body.to_map().get("QuotaDetails") or {}
    total = int(float(q.get("ActualMinQuota", {}).get("GPU", 0)))
    used = int(float(q.get("UsedQuota", {}).get("GPU", 0)))
    q_cpu = float(q.get("ActualMinQuota", {}).get("CPU", 0)) - float(q.get("UsedQuota", {}).get("CPU", 0))
    q_mem = gib(q.get("ActualMinQuota", {}).get("Memory")) - gib(q.get("UsedQuota", {}).get("Memory"))
    nodes = cli.list_nodes(m.ListNodesRequest(quota_id=QUOTA, page_size=100, verbose=True)).body.to_map().get("Nodes") or []
    def fits(cpu, mem):
        return q_cpu >= cpu and q_mem >= mem and any(
            int(n.get("GPU") or 0) - int(float(n.get("RequestGPU") or 0)) >= 1
            and float(n.get("AllocatableCPU") or 0) - float(n.get("RequestCPU") or 0) >= cpu + CPU_MARGIN
            and gib(n.get("AllocatableMemory")) - gib(n.get("RequestMemory")) >= mem
            and n.get("NodeStatus") == "Ready"
            for n in nodes)

    room = {"eval": fits(NEED_CPU, NEED_MEM_GI), "cache": fits(CACHE_CPU, CACHE_MEM_GI)}
    wl = cli.list_quota_workloads(QUOTA, m.ListQuotaWorkloadsRequest(page_size=100, show_own=False)).body.to_map()
    wls = wl.get("Workloads") or []
    queued = [w for w in wls if w.get("Status") == "Enqueued" or w.get("WorkloadStatus") == "Queuing"]
    ours = [w for w in wls if w.get("UserId") == OUR_UID and w.get("WorkloadType") == "dlc"
            and w.get("WorkloadStatus") in ("Running", "Queuing")]
    our_gpu = sum(int(w.get("Resource", {}).get("GPU") or 0) for w in ours)
    return total - used, len(queued), our_gpu, room


def read_queue() -> list:
    items = []
    if QUEUE.exists():
        for line in QUEUE.read_text().splitlines():
            p = line.split("#", 1)[0].split()
            if len(p) >= 7:
                tag, cdir, cname, kind, task, shard, eps = p[:7]
                items.append(dict(tag=tag, cdir=cdir, cname=cname, kind=kind, task=task,
                                  shard=shard if kind == "cache" else int(shard),
                                  eps=int(eps), ready=p[7] if len(p) > 7 else None,
                                  key=f"{tag}|{task}|{shard}"))
    return items


def eligible(it: dict) -> bool:
    if it["kind"] == "cache":
        return True
    return (Path(it["cdir"]) / it["cname"]).exists() and (it["ready"] is None or Path(it["ready"]).exists())


def hold_dir(it: dict) -> str:
    dst = HOLD / it["tag"]
    if not (dst / it["cname"]).exists():
        dst.mkdir(parents=True, exist_ok=True)
        src = Path(it["cdir"])
        os.link(src / it["cname"], dst / it["cname"])
        for name in ("config.yaml", "normalization_stats.npy", "tokenizer"):
            if (src / name).exists() and not (dst / name).exists():
                subprocess.run(["cp", "-rl", str(src / name), str(dst / name)], check=True)
        log(f"hold: {dst} <- {src}/{it['cname']}")
    return str(dst)


def submit(it: dict) -> str:
    if it["kind"] == "cache":
        tag = f"{it['tag']}_{it['task']}_{it['shard']}"
        cmd = f"PLAN={it['task']}:{it['shard']}:{it['eps']} TAG={tag} bash /mnt/cpfs/workspace/memory-openwam/jobs/rmbench_expert_cache.sh"
        name = f"mo-rmb-cache-{it['task']}-s{it['shard']}".replace("_", "-")[:120]
        r = dlc("submit", "--config_path", CONFIG, "--display_name", name, "--user_command", cmd,
                "--cpu", str(CACHE_CPU), "--memory", f"{CACHE_MEM_GI}Gi", "--dry_run", "false")
        return r.get("JobId", "")
    cdir = hold_dir(it)
    cmd = (f"CKPT_DIR={cdir} CKPT_NAME={it['cname']} TASK={it['task']} TEST_NUM={it['eps']} SEED={it['shard']} "
           f"RUN_TAG={it['tag']} " + (f"POLICY_CONFIG={QPOS_CFG} " if it["kind"] == "qpos" else "")
           + "bash /mnt/cpfs/workspace/memory-openwam/jobs/eval_rmbench_5kpro.sh")
    name = f"mo-rmb-fill-{it['tag']}-{it['task']}-s{it['shard']}".replace("_", "-")[:120]
    r = dlc("submit", "--config_path", CONFIG, "--display_name", name, "--user_command", cmd, "--dry_run", "false")
    return r.get("JobId", "")


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv(DLC_ENV[1])
    from alibabacloud_credentials.client import Client as CredClient
    from alibabacloud_paistudio20220112 import models as m
    from alibabacloud_paistudio20220112.client import Client
    from alibabacloud_tea_openapi.models import Config

    cli = Client(Config(credential=CredClient(), region_id="cn-wulanchabu", endpoint="pai.cn-wulanchabu.aliyuncs.com"))
    log(f"start: cap {CAP} GPU, queue max {QUEUE_MAX_S}s, poll {POLL}s")
    fails_in_row = 0
    last_block = None
    # After we withdraw a job that sat in the queue, the API's "free" numbers are not trustworthy (2026-10-02: the 3rd
    # pod re-queued every 20 min for 2 h). Do not submit again until one of our jobs ends (frees real room), or
    # HOLD_MAX_S passes -- no repeated queueing in front of other users.
    held_since = 0.0
    while True:
        try:
            st = ledger_state()
            waiting_start = False  # a submission of ours that is not running yet
            # 1) track our in-flight jobs
            for key, s in st.items():
                if not s.get("job") or s.get("final"):
                    continue
                r = dlc("status", s["job"])
                status, code, msg = r.get("Status", ""), r.get("ReasonCode", ""), r.get("ReasonMessage", "")
                if status in ("Succeeded", "Failed", "Stopped"):
                    evicted = code == "JobEvicted" or "evict" in msg.lower() or "preempt" in msg.lower()
                    ledger_add(ev="final", key=key, job=s["job"], status=status, reason=f"{code} {msg}"[:300],
                               evicted=evicted)
                    log(f"{key} {s['job']} -> {status} {code}")
                    if status == "Stopped" and "stopped by" in msg and OUR_UID not in msg:
                        PAUSE.write_text(f"{s['job']} {msg}\n")
                        log(f"PAUSE: our job was stopped by someone else: {msg}")
                    elif status == "Failed" and not evicted:
                        fails_in_row += 1
                        if fails_in_row >= 2:
                            PAUSE.write_text(f"two failures in a row, last {s['job']} {code} {msg}\n")
                            log("PAUSE: two non-eviction failures in a row")
                    elif status == "Succeeded":
                        fails_in_row = 0
                    if held_since:
                        log("hold released: one of our jobs ended")
                        held_since = 0.0
                    continue
                queued = status == "Queuing" or code == "JobEnqueued"
                if queued and time.time() - s["submit_ts"] > QUEUE_MAX_S:
                    dlc("stop", s["job"], "--yes")
                    ledger_add(ev="final", key=key, job=s["job"], status="Withdrawn", reason="queued too long")
                    log(f"{key} {s['job']} queued > {QUEUE_MAX_S}s -> withdrawn; hold until one of ours ends")
                    held_since = time.time()
                    time.sleep(QUEUE_MAX_S)  # back off: the cards are not really free
                    break
                if status != "Running":
                    waiting_start = True
            else:
                # 2) maybe submit one more
                if held_since and time.time() - held_since > HOLD_MAX_S:
                    log("hold expired")
                    held_since = 0.0
                if PAUSE.exists() or waiting_start or held_since:
                    time.sleep(POLL)
                    continue
                free, n_queued, our_gpu, room = quota_view(cli, m)
                block = None if (free >= 1 and n_queued == 0 and our_gpu < CAP and any(room.values())) else \
                    f"free GPU {free}, queued {n_queued}, ours {our_gpu}, cpu/mem room {room}"
                if block != last_block:
                    log(f"waiting: {block}" if block else "room available")
                    last_block = block
                if block is None:
                    st = ledger_state()
                    for it in read_queue():
                        s = st.get(it["key"], {})
                        if s.get("job") and s.get("final") is None:
                            continue  # in flight
                        if s.get("final") == "Succeeded":
                            continue
                        if s.get("final") == "Failed" and s.get("evictions", 0) == 0:
                            continue  # real failure: not retried automatically
                        if s.get("evictions", 0) > MAX_EVICT:
                            continue
                        if not eligible(it):
                            continue
                        if not room["cache" if it["kind"] == "cache" else "eval"]:
                            continue  # this pod size does not fit right now; a smaller item further down may
                        job = submit(it)
                        if job:
                            ledger_add(ev="submit", key=it["key"], job=job, ts=time.time())
                            log(f"submit {it['key']} -> {job} (free {free}, queued {n_queued}, ours {our_gpu})")
                        else:
                            log(f"submit {it['key']} FAILED (no JobId)")
                        break
        except Exception as e:  # noqa: BLE001 -- keep polling through API hiccups
            log(f"error: {e!r}")
        time.sleep(POLL)


if __name__ == "__main__":
    main()
