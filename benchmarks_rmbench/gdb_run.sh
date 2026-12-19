#!/usr/bin/env bash
# Debugging helper: run a command under gdb; on a fatal signal print the native backtrace of the
# faulting thread + all threads, then re-deliver the signal (so Python's faulthandler still prints the
# Python stack). Used via RMBENCH_PY_PREFIX="bash .../gdb_run.sh" in openwam_rmbench_eval.sh.
#   bash gdb_run.sh <program> [args...]
# GDB_BREAK_FUNCS="f1,f2": also log a backtrace (and continue) every time one of these functions is entered,
# e.g. vk_device_enable_threaded_submit,vk_queue_start_submit_thread (when Mesa starts its submit thread).
set -u
prog="$(command -v "$1")"; shift
cmds="$(mktemp /tmp/gdb_cmds.XXXXXX)"
{
  echo "set breakpoint pending on"
  IFS=',' read -ra fs <<<"${GDB_BREAK_FUNCS:-}"
  for f in "${fs[@]}"; do
    [[ -z "$f" ]] && continue
    printf 'break %s\ncommands\nsilent\nprintf "\\n===== GDB BREAK %s =====\\n"\nbt 40\ncontinue\nend\n' "$f" "$f"
  done
} > "$cmds"
exec gdb -q -batch -nx \
  -ex "set pagination off" -ex "set confirm off" -ex "set print thread-events off" \
  -ex "set print inferior-events off" -ex "set width 0" \
  -ex "handle SIGPIPE nostop noprint pass" -ex "handle SIGUSR1 nostop noprint pass" \
  -ex "handle SIGUSR2 nostop noprint pass" -ex "handle SIGCHLD nostop noprint pass" \
  -ex "handle SIG32 nostop noprint pass" -ex "handle SIG33 nostop noprint pass" -ex "handle SIG34 nostop noprint pass" \
  -x "$cmds" \
  -ex "run" \
  -ex "echo \n===== GDB STOP: faulting thread =====\n" -ex "info program" -ex "bt 80" \
  -ex "echo \n===== GDB: registers / code =====\n" -ex "info registers rip rsp rdi rsi rax r12" -ex "x/6i \$pc" \
  -ex "echo \n===== GDB: shared lib of pc =====\n" -ex "info symbol \$pc" \
  -ex "echo \n===== GDB: all threads =====\n" -ex "thread apply all bt 25" \
  -ex "echo \n===== GDB: re-deliver signal =====\n" -ex "signal SIGSEGV" \
  --args "$prog" "$@"
