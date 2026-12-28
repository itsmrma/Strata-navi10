#!/usr/bin/env bash
# Configure Fedora BLS GRUB entries and systemd headless targets for Strata AI:
#   1. "Fedora (Strata AI Headless - Qwen4)"          -> systemd.unit=strata.target (existing Qwen4 setup)
#   2. "Fedora (Strata AI Headless - Mistral 5 Nano)" -> systemd.unit=strata-mistral5.target (Mistral 5 Nano 256K Q8_0)
# Usage: sudo bash fix-grub-strata.sh
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "Esegui questo script con sudo: sudo bash $0" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_USER="${STRATA_USER:-${SUDO_USER:-$(stat -c '%U' "$SCRIPT_DIR")}}"
RUN_GROUP="$(id -gn "$RUN_USER")"
USER_HOME="$(getent passwd "$RUN_USER" | cut -d: -f6)"
QWEN4_CFG="${STRATA_QWEN4_CONFIG:-$USER_HOME/Strata/strata-lan.json}"
M5_CFG="${STRATA_MISTRAL5_CONFIG:-$SCRIPT_DIR/mistral-5-nano/data/strata-mistral-5-nano.json}"
STRATA_API_KEY_VAL="${STRATA_API_KEY:-strata-local}"

# Compute AMDGPU/TTM pinned-RAM kernel params for headless AI boot (80% of total RAM, keeping >=6 GiB
# free for Fedora headless OS + SSD PLE page cache so 200K-context prefills never thrash or OOM).
# Default Linux TTM caps pinned RAM at 50% (~15.6 GiB on 32 GiB); 80% (~25.0 GiB on 32 GiB) gives
# ample headroom for both Qwen4-35B-A3B (256K lazy KV + experts) and Mistral 5 Nano.
read -r TTM_PAGES TTM_GTT_MIB TOTAL_RAM_GIB < <(python3 - <<'PY'
mem_kib = 0
with open("/proc/meminfo", encoding="utf-8") as f:
    for line in f:
        if line.startswith("MemTotal:"):
            mem_kib = int(line.split()[1])
            break
total_gib = mem_kib / (1024 * 1024)
# Keep at least 6 GiB for Linux headless kernel + page cache, capped at 80% of RAM
target_kib = min(int(mem_kib * 0.80), max(mem_kib - 6291456, mem_kib // 2))
pages = target_kib // 4
gtt_mib = target_kib // 1024
print(pages, gtt_mib, f"{total_gib:.1f}")
PY
)

echo "=== 1. Stato attuale ==="
echo "Repo: $SCRIPT_DIR | User: $RUN_USER:$RUN_GROUP | RAM: ${TOTAL_RAM_GIB} GiB -> TTM pinned limit: ${TTM_GTT_MIB} MiB (${TTM_PAGES} pages)"
echo "Qwen4 config: $QWEN4_CFG"
echo "Mistral 5 config: $M5_CFG"
echo "--- /boot/loader/entries ---"
ls -la /boot/loader/entries/
for f in /boot/loader/entries/*.conf; do
  echo ">> $f"
  grep -E '^(title|linux|options) ' "$f" || true
done
echo "--- grub2-editenv list ---"
grub2-editenv list || true
echo "--- Windows menuentries in /boot/grub2/grub.cfg ---"
grep -E "^menuentry " /boot/grub2/grub.cfg | grep -i windows || echo "(nessuna trovata)"

echo
echo "=== 2. Aggiorno strata.service/target (Qwen4 + MTP) e strata-mistral5.service/target (Mistral 5 Nano) ==="
cat > /etc/systemd/system/strata.service <<EOF
[Unit]
Description=Strata AI Inference Server (LAN - Qwen4-35B-A3B 256K + MTP)
After=network-online.target
Wants=network-online.target
Conflicts=strata-mistral5.service

[Service]
Type=simple
User=${RUN_USER}
Group=${RUN_GROUP}
WorkingDirectory=${SCRIPT_DIR}
Environment=STRATA_CONFIG=${QWEN4_CFG}
Environment=STRATA_QWEN_MAX_CONTEXT=${STRATA_QWEN_MAX_CONTEXT:-262144}
Environment=STRATA_QWEN_KV_RESIDENT=${STRATA_QWEN_KV_RESIDENT:-4096}
Environment=STRATA_QWEN_PREFILL=${STRATA_QWEN_PREFILL:-auto}
Environment=STRATA_QWEN_SPEC=${STRATA_QWEN_SPEC:-4}
Environment=STRATA_QWEN_SPEC_MIN_P=${STRATA_QWEN_SPEC_MIN_P:-0.35}
Environment=STRATA_QWEN_MTP_Q4=${STRATA_QWEN_MTP_Q4:-head}
Environment=STRATA_QWEN_REASONING_EFFORT=${STRATA_QWEN_REASONING_EFFORT:-low}
Environment=STRATA_QWEN_VRAM_RESERVE_MIB=${STRATA_QWEN_VRAM_RESERVE_MIB:-128}
Environment=STRATA_HEADLESS=1
Environment=STRATA_HOST=0.0.0.0
Environment=STRATA_PORT=8080
Environment=STRATA_API_KEY=${STRATA_API_KEY_VAL}
OOMScoreAdjust=-500
LimitMEMLOCK=infinity
LimitRTTIME=infinity
LimitNOFILE=1048576
ExecStart=/usr/bin/bash ${SCRIPT_DIR}/start-lan.sh
Restart=on-failure
RestartSec=5

[Install]
WantedBy=strata.target
EOF

cat > /etc/systemd/system/strata.target <<'EOF'
[Unit]
Description=Strata AI Headless Mode - Qwen4 + MTP (No GUI)
Requires=multi-user.target strata.service
After=multi-user.target
Conflicts=graphical.target gdm.service display-manager.service strata-mistral5.target strata-mistral5.service
AllowIsolate=yes
EOF

cat > /etc/systemd/system/strata-mistral5.service <<EOF
[Unit]
Description=Strata AI Inference Server (LAN - Mistral 5 Nano 256K Q8_0)
After=network-online.target
Wants=network-online.target
Conflicts=strata.service

[Service]
Type=simple
User=${RUN_USER}
Group=${RUN_GROUP}
WorkingDirectory=${SCRIPT_DIR}
Environment=STRATA_CONFIG=${M5_CFG}
Environment=STRATA_HEADLESS=1
Environment=STRATA_HOST=0.0.0.0
Environment=STRATA_PORT=8080
Environment=STRATA_API_KEY=${STRATA_API_KEY_VAL}
OOMScoreAdjust=-500
LimitMEMLOCK=infinity
LimitRTTIME=infinity
LimitNOFILE=1048576
ExecStart=/usr/bin/bash ${SCRIPT_DIR}/start-lan.sh
Restart=on-failure
RestartSec=5

[Install]
WantedBy=strata-mistral5.target
EOF

cat > /etc/systemd/system/strata-mistral5.target <<'EOF'
[Unit]
Description=Strata AI Headless Mode - Mistral 5 Nano (No GUI)
Requires=multi-user.target strata-mistral5.service
After=multi-user.target
Conflicts=graphical.target gdm.service display-manager.service strata.target strata.service
AllowIsolate=yes
EOF

cat > /etc/systemd/system/strata-hw-tune.service <<'EOF'
[Unit]
Description=Strata AI Safe Headless Hardware Tuning (Stock Limits: GPU COMPUTE profile, CPU EPP performance, THP defer)
After=systemd-udevd.service multi-user.target
Before=strata.service strata-mistral5.service
Conflicts=graphical.target gdm.service display-manager.service

[Service]
Type=oneshot
RemainAfterExit=yes
# 100% stock hardware limits (no overclock, no voltage/power-cap changes):
# - AMD factory COMPUTE power profile (index 5) keeps GPU clocks steady between CPU-expert waits.
# - AMD P-State EPP=performance minimizes Zen 3 boost ramp-up latency out of MWAITX.
# - THP enabled=madvise + defrag=defer lets Strata's MADV_HUGEPAGE work without compaction stalls.
# - vm.swappiness=10 & vfs_cache_pressure=50 keep mmap'd experts and PLE SSD pages hot at 160K-200K.
ExecStart=/usr/bin/bash -c '\
  for d in /sys/class/drm/card*/device; do \
    [ -w "$d/power_dpm_force_performance_level" ] && [ -w "$d/pp_power_profile_mode" ] && \
      echo manual > "$d/power_dpm_force_performance_level" && \
      echo 5 > "$d/pp_power_profile_mode" || true; \
  done; \
  for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do \
    [ -w "$f" ] && echo performance > "$f" || true; \
  done; \
  [ -w /sys/kernel/mm/transparent_hugepage/enabled ] && echo madvise > /sys/kernel/mm/transparent_hugepage/enabled || true; \
  [ -w /sys/kernel/mm/transparent_hugepage/defrag ] && echo defer > /sys/kernel/mm/transparent_hugepage/defrag || true; \
  sysctl -q -w vm.swappiness=10 vm.vfs_cache_pressure=50 2>/dev/null || true'

[Install]
WantedBy=strata.target strata-mistral5.target
EOF

mkdir -p /etc/systemd/system/strata.target.wants /etc/systemd/system/strata-mistral5.target.wants
ln -sf /etc/systemd/system/strata.service /etc/systemd/system/strata.target.wants/strata.service
ln -sf /etc/systemd/system/strata-mistral5.service /etc/systemd/system/strata-mistral5.target.wants/strata-mistral5.service
ln -sf /etc/systemd/system/strata-hw-tune.service /etc/systemd/system/strata.target.wants/strata-hw-tune.service
ln -sf /etc/systemd/system/strata-hw-tune.service /etc/systemd/system/strata-mistral5.target.wants/strata-hw-tune.service
if [[ -f /etc/systemd/system/amd-fan-control-strata.service ]]; then
  ln -sf /etc/systemd/system/amd-fan-control-strata.service /etc/systemd/system/strata.target.wants/amd-fan-control-strata.service
  ln -sf /etc/systemd/system/amd-fan-control-strata.service /etc/systemd/system/strata-mistral5.target.wants/amd-fan-control-strata.service
  echo "Abilitato amd-fan-control-strata.service per strata.target e strata-mistral5.target"
fi

systemctl daemon-reload

echo
echo "=== 3. Ricreo le entry BLS di GRUB dall'ultimo kernel Fedora ==="
LATEST_CONF="$(ls -1t /boot/loader/entries/*.conf | grep -vE 'rescue|fedora-strata-ai\.conf|fedora-strata-mistral5\.conf' | head -n 1)"
if [[ -z "$LATEST_CONF" ]]; then
  echo "ERRORE: nessun file BLS valido trovato in /boot/loader/entries/" >&2
  exit 1
fi
echo "Base kernel BLS: $LATEST_CONF"

make_bls_entry() {
  local dst="$1"
  local title="$2"
  local unit="$3"
  cp "$LATEST_CONF" "$dst"
  python3 - "$dst" "$title" "$unit" "$TTM_PAGES" "$TTM_GTT_MIB" <<'PY'
import pathlib
import sys

p = pathlib.Path(sys.argv[1])
title, unit, ttm_pages, gtt_mib = sys.argv[2:6]
lines = p.read_text(encoding="utf-8").splitlines()
out = []
for line in lines:
    if line.startswith("title "):
        line = f"title {title}"
    elif line.startswith("options "):
        tokens = line.split()[1:]
        tokens = [
            t for t in tokens
            if t != "rhgb"
            and not t.startswith(("systemd.unit=", "ttm.pages_limit=", "ttm.page_pool_size=", "amdgpu.gttsize=", "iommu="))
        ]
        tokens.extend([
            f"systemd.unit={unit}",
            "iommu=pt",
            f"ttm.pages_limit={ttm_pages}",
            f"ttm.page_pool_size={ttm_pages}",
            f"amdgpu.gttsize={gtt_mib}",
        ])
        line = "options " + " ".join(tokens)
    out.append(line)
p.write_text("\n".join(out) + "\n", encoding="utf-8")
PY
}

make_bls_entry "/boot/loader/entries/fedora-strata-ai.conf" \
  "Fedora (Strata AI Headless - Qwen4 + MTP)" \
  "strata.target"

make_bls_entry "/boot/loader/entries/fedora-strata-mistral5.conf" \
  "Fedora (Strata AI Headless - Mistral 5 Nano)" \
  "strata-mistral5.target"

echo
echo "=== 4. Disabilito auto-hide e mantengo Windows come default in GRUB ==="
grub2-editenv - unset menu_auto_hide || true

if ! grep -q '^GRUB_DEFAULT=saved' /etc/default/grub; then
  sed -i 's|^GRUB_DEFAULT=.*|GRUB_DEFAULT=saved|' /etc/default/grub
  echo "Aggiornato GRUB_DEFAULT=saved in /etc/default/grub"
fi

WIN_ENTRY="$(grep -E "^menuentry " /boot/grub2/grub.cfg | grep -i windows | head -n 1 | sed -E "s/^menuentry '([^']+)'.*/\1/; s/^menuentry \"([^\"]+)\".*/\1/")"
if [[ -z "$WIN_ENTRY" ]]; then
  echo "Entry Windows non trovata in /boot/grub2/grub.cfg, rigenero con grub2-mkconfig..."
  grub2-mkconfig -o /boot/grub2/grub.cfg
  WIN_ENTRY="$(grep -E "^menuentry " /boot/grub2/grub.cfg | grep -i windows | head -n 1 | sed -E "s/^menuentry '([^']+)'.*/\1/; s/^menuentry \"([^\"]+)\".*/\1/")"
fi

if [[ -n "$WIN_ENTRY" ]]; then
  echo "Imposto default GRUB a: $WIN_ENTRY"
  grub2-set-default "$WIN_ENTRY"
else
  echo "ATTENZIONE: nessuna entry Windows trovata in /boot/grub2/grub.cfg (lascio il default attuale)." >&2
fi

echo
echo "=== 5. Verifica finale ==="
echo "--- /boot/loader/entries/fedora-strata-ai.conf ---"
cat /boot/loader/entries/fedora-strata-ai.conf
echo "--- /boot/loader/entries/fedora-strata-mistral5.conf ---"
cat /boot/loader/entries/fedora-strata-mistral5.conf
echo "--- grub2-editenv list ---"
grub2-editenv list
echo "--- strata.target ---"
cat /etc/systemd/system/strata.target
echo "--- strata.service ---"
cat /etc/systemd/system/strata.service
echo "--- strata-mistral5.target ---"
cat /etc/systemd/system/strata-mistral5.target
echo "--- strata-mistral5.service ---"
cat /etc/systemd/system/strata-mistral5.service
if [[ ! -f "$M5_CFG" ]]; then
  echo
  echo "NOTA: $M5_CFG non esiste ancora — esegui ./mistral-5-nano/setup.sh <percorso-gguf> prima di riavviare in modalita Mistral 5 Nano."
fi
echo "FATTO!"
