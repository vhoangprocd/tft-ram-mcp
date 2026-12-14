#!/usr/bin/env bash
set -u

TFT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${TFT_DIR}/logs"
SUMMARY_LOG="${LOG_DIR}/ranked_until_top1.log"
LATEST_LOG="${LOG_DIR}/ranked_loop_latest.log"
TARGET_TOP1=20
PRIMARY_SERIAL="${TFT_ADB_SERIAL:-}"
MDNS_PREFIX="${TFT_MDNS_PREFIX:-adb-}"
MAX_CONSECUTIVE_ERRORS=8

mkdir -p "${LOG_DIR}"
touch "${SUMMARY_LOG}"

ts() {
  date '+%Y-%m-%d %H:%M:%S'
}

count_top1() {
  local c
  c=$(grep -c 'placement=1 ' "${SUMMARY_LOG}" 2>/dev/null || true)
  echo "${c:-0}"
}

next_match_num() {
  python3 - "${SUMMARY_LOG}" <<'PY'
import re, sys
p = sys.argv[1]
mx = 0
try:
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = re.search(r"match#(\d+)", line)
            if m:
                mx = max(mx, int(m.group(1)))
except FileNotFoundError:
    pass
print(mx + 1)
PY
}

is_serial_ready() {
  local s="$1"
  timeout 6 adb devices < /dev/null 2>/dev/null | tr -d '\r' | awk -v ser="$s" '$1==ser && $2=="device" {found=1} END {exit !found}'
}

ensure_adb() {
  local attempt endpoint
  for attempt in 1 2 3 4 5; do
    if [[ -n "${PRIMARY_SERIAL}" ]]; then
      if is_serial_ready "${PRIMARY_SERIAL}"; then
        SERIAL="${PRIMARY_SERIAL}"
        return 0
      fi
      timeout 8 adb connect "${PRIMARY_SERIAL}" < /dev/null >/dev/null 2>&1 || true
      sleep 1
      if is_serial_ready "${PRIMARY_SERIAL}"; then
        SERIAL="${PRIMARY_SERIAL}"
        return 0
      fi
    fi

    # Fallback via adb mdns services
    endpoint=$(timeout 6 adb mdns services < /dev/null 2>/dev/null | tr -d '\r' | awk -v pfx="${MDNS_PREFIX}" '$0 ~ pfx {print $NF}' | head -n 1 || true)
    if [[ -n "${endpoint}" ]]; then
      timeout 8 adb connect "${endpoint}" < /dev/null >/dev/null 2>&1 || true
      sleep 1
      if is_serial_ready "${endpoint}"; then
        SERIAL="${endpoint}"
        return 0
      fi
    fi

    # Check if any ADB device is already online
    endpoint=$(timeout 6 adb devices < /dev/null 2>/dev/null | tr -d '\r' | awk '$2=="device" {print $1; exit}' || true)
    if [[ -n "${endpoint}" ]]; then
      SERIAL="${endpoint}"
      return 0
    fi

    echo "[$(ts)] [loop] ADB not ready (attempt ${attempt}/5), retrying in 5s..."
    sleep 5
  done
  return 1
}

read_battery_sysfs() {
  local ser="$1"
  timeout 8 adb -s "${ser}" shell "su -c 'cat /sys/class/power_supply/battery/capacity /sys/class/power_supply/battery/temp /sys/class/power_supply/battery/status'" < /dev/null 2>/dev/null | tr -d '\r'
}

check_battery_guard() {
  local ser="$1"
  local out cap temp status low_hits=0 i
  for i in 1 2 3; do
    out=$(read_battery_sysfs "${ser}" || true)
    cap=$(printf '%s\n' "${out}" | sed -n '1p')
    temp=$(printf '%s\n' "${out}" | sed -n '2p')
    status=$(printf '%s\n' "${out}" | sed -n '3p')
    if [[ ! "${cap}" =~ ^[0-9]+$ ]]; then
      echo "[$(ts)] [loop] battery sysfs read unclear (attempt ${i}/3): '${out}'"
      return 0
    fi
    if (( cap <= 12 )) && [[ "${status}" != "Charging" && "${status}" != "Full" ]]; then
      low_hits=$((low_hits + 1))
      echo "[$(ts)] [loop] battery_guard check ${i}/3: cap=${cap}% temp=${temp} status=${status} (LOW UNPLUGGED)"
      if (( i < 3 )); then
        sleep 5
      fi
    else
      echo "[$(ts)] [loop] battery ok: cap=${cap}% temp=${temp} status=${status}"
      return 0
    fi
  done
  if (( low_hits >= 3 )); then
    echo "[$(ts)] [loop] STOP: battery_guard confirmed <= 12% unplugged via 3 sysfs checks."
    return 1
  fi
  return 0
}

echo "[$(ts)] [loop] Starting autonomous Ranked Top1 campaign (current=$(count_top1)/${TARGET_TOP1})"

consecutive_errors=0
SERIAL="${PRIMARY_SERIAL}"

while true; do
  cur_top1=$(count_top1)
  if (( cur_top1 >= TARGET_TOP1 )); then
    echo "[$(ts)] [loop] GOAL REACHED: top1_progress=${cur_top1}/${TARGET_TOP1}. Stopping cleanly."
    exit 0
  fi

  if (( consecutive_errors >= MAX_CONSECUTIVE_ERRORS )); then
    echo "[$(ts)] [loop] STOP: reached ${consecutive_errors} consecutive script errors."
    exit 1
  fi

  if ! ensure_adb; then
    consecutive_errors=$((consecutive_errors + 1))
    echo "[$(ts)] [loop] ERROR: ADB unavailable (consecutive_errors=${consecutive_errors}/${MAX_CONSECUTIVE_ERRORS}). Sleeping 15s..."
    sleep 15
    continue
  fi

  if ! check_battery_guard "${SERIAL}"; then
    exit 0
  fi

  # Lock AMOLED screen to 0 nits and disable vibration
  timeout 25 python3 "${TFT_DIR}/device_guard.py" --serial "${SERIAL}" < /dev/null || echo "[$(ts)] [loop] WARN: device_guard.py returned $?"

  mnum=$(next_match_num)
  echo "[$(ts)] [loop] Launching match#${mnum} on ${SERIAL} (top1_progress=${cur_top1}/${TARGET_TOP1})"

  set -o pipefail
  python3 -u "${TFT_DIR}/smart_autoplay.py" --serial "${SERIAL}" --single-match --queue ranked --max-minutes 55 < /dev/null 2>&1 | tee "${LATEST_LOG}"
  rc=${PIPESTATUS[0]}
  set +o pipefail

  echo "[$(ts)] [loop] smart_autoplay.py exited with rc=${rc}"

  parse_out=$(python3 - "${LATEST_LOG}" "${SUMMARY_LOG}" "${mnum}" "${TARGET_TOP1}" "${LOG_DIR}" <<'PY'
import json, os, re, shutil, sys
from datetime import datetime

latest_log, summary_log, mnum, target_top1, log_dir = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]

summary = None
with open(latest_log, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        idx = line.find("[smart] MATCH SUMMARY:")
        if idx != -1:
            raw = line[idx + len("[smart] MATCH SUMMARY:"):].strip()
            try:
                summary = json.loads(raw)
            except Exception:
                pass

if not summary:
    print("STATUS=NO_SUMMARY")
    sys.exit(0)

# Count existing top1
cur_top1 = 0
if os.path.exists(summary_log):
    with open(summary_log, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "placement=1 " in line:
                cur_top1 += 1

match_id = summary.get("match_id")
placement = summary.get("placement")
final_comp = summary.get("final_comp") or "unknown"
final_stage = summary.get("final_stage") or "unknown"
final_level = summary.get("final_level")
final_hp = summary.get("final_hp")
duration_s = summary.get("duration_s")
exit_reason = summary.get("exit_reason") or "unknown"

if placement == 1:
    cur_top1 += 1

now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
dur_str = f"{float(duration_s):.1f}" if duration_s is not None else "0.0"
line_out = (
    f"[{now_str}] match#{mnum} match_id={match_id} placement={placement} "
    f"final_comp={final_comp} final_stage={final_stage} final_level={final_level} "
    f"final_hp={final_hp} duration_s={dur_str} exit_reason={exit_reason} "
    f"top1_progress={cur_top1}/{target_top1}"
)

with open(summary_log, "a", encoding="utf-8") as f:
    f.write(line_out + "\n")

if match_id:
    dst = os.path.join(log_dir, f"ranked_match_{match_id}.log")
else:
    dst = os.path.join(log_dir, f"ranked_match_m{mnum}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
shutil.copyfile(latest_log, dst)

print(f"STATUS=OK")
print(f"EXIT_REASON={exit_reason}")
print(f"PLACEMENT={placement}")
print(f"TOP1={cur_top1}")
print(f"LINE={line_out}")
PY
  )

  echo "[$(ts)] [loop] Parse result: ${parse_out//$'\n'/ | }"

  status_val=$(printf '%s\n' "${parse_out}" | awk -F= '$1=="STATUS"{print $2}')
  exit_reason_val=$(printf '%s\n' "${parse_out}" | awk -F= '$1=="EXIT_REASON"{print $2}')
  placement_val=$(printf '%s\n' "${parse_out}" | awk -F= '$1=="PLACEMENT"{print $2}')

  if [[ "${status_val}" == "OK" ]]; then
    if [[ "${exit_reason_val}" == "battery_guard" ]]; then
      echo "[$(ts)] [loop] smart_autoplay reported battery_guard; verifying via 3 sysfs checks..."
      if ! check_battery_guard "${SERIAL}"; then
        exit 0
      fi
    fi

    if [[ "${exit_reason_val}" == "completed" ]] || [[ "${placement_val}" =~ ^[1-8]$ ]]; then
      consecutive_errors=0
    else
      consecutive_errors=$((consecutive_errors + 1))
      echo "[$(ts)] [loop] Non-completed match (exit_reason=${exit_reason_val}, rc=${rc}), consecutive_errors=${consecutive_errors}/${MAX_CONSECUTIVE_ERRORS}"
    fi
  else
    consecutive_errors=$((consecutive_errors + 1))
    err_copy="${LOG_DIR}/ranked_match_err_$(date '+%Y%m%d_%H%M%S').log"
    cp -f "${LATEST_LOG}" "${err_copy}" 2>/dev/null || true
    echo "[$(ts)] [loop] ERROR: No MATCH SUMMARY found (rc=${rc}, saved=${err_copy}), consecutive_errors=${consecutive_errors}/${MAX_CONSECUTIVE_ERRORS}"
  fi

  cur_top1=$(count_top1)
  if (( cur_top1 >= TARGET_TOP1 )); then
    echo "[$(ts)] [loop] GOAL REACHED: top1_progress=${cur_top1}/${TARGET_TOP1}. Stopping cleanly."
    exit 0
  fi

  sleep 5
done
