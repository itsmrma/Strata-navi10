#!/usr/bin/env bash
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "Esegui questo script con sudo: sudo bash $0" >&2
  exit 1
fi

echo "=== 1. Stato attuale ==="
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
echo "=== 2. Aggiorno strata.target (blocca esplicitamente GUI/GDM) ==="
cat > /etc/systemd/system/strata.target <<'EOF'
[Unit]
Description=Strata AI Headless Mode (No GUI)
Requires=multi-user.target strata.service
After=multi-user.target
Conflicts=graphical.target gdm.service display-manager.service
AllowIsolate=yes
EOF
systemctl daemon-reload

echo
echo "=== 3. Ricreo /boot/loader/entries/fedora-strata-ai.conf dall'ultimo kernel ==="
LATEST_CONF="$(ls -1t /boot/loader/entries/*.conf | grep -vE 'rescue|fedora-strata-ai\.conf' | head -n 1)"
if [[ -z "$LATEST_CONF" ]]; then
  echo "ERRORE: nessun file BLS valido trovato in /boot/loader/entries/" >&2
  exit 1
fi
echo "Base: $LATEST_CONF"

cp "$LATEST_CONF" /boot/loader/entries/fedora-strata-ai.conf
# Titolo chiaro
sed -i 's|^title .*|title Fedora (Strata AI Headless)|' /boot/loader/entries/fedora-strata-ai.conf
# Rimuove eventuali vecchi systemd.unit=..., rimuove rhgb (splash grafico), aggiunge systemd.unit=strata.target
python3 - <<'PY'
import pathlib, re
p = pathlib.Path("/boot/loader/entries/fedora-strata-ai.conf")
lines = p.read_text(encoding="utf-8").splitlines()
out = []
for line in lines:
    if line.startswith("options "):
        tokens = line.split()[1:]
        tokens = [t for t in tokens if t != "rhgb" and not t.startswith("systemd.unit=")]
        tokens.append("systemd.unit=strata.target")
        line = "options " + " ".join(tokens)
    out.append(line)
p.write_text("\n".join(out) + "\n", encoding="utf-8")
PY

echo
echo "=== 4. Disabilito auto-hide e imposto Windows come default in GRUB ==="
grub2-editenv - unset menu_auto_hide || true

# Verifica se GRUB_DEFAULT=saved e' impostato in /etc/default/grub
if ! grep -q '^GRUB_DEFAULT=saved' /etc/default/grub; then
  sed -i 's|^GRUB_DEFAULT=.*|GRUB_DEFAULT=saved|' /etc/default/grub
  echo "Aggiornato GRUB_DEFAULT=saved in /etc/default/grub"
fi

# Cerca la entry di Windows in /boot/grub2/grub.cfg
WIN_ENTRY="$(grep -E "^menuentry " /boot/grub2/grub.cfg | grep -i windows | head -n 1 | sed -E "s/^menuentry '([^']+)'.*/\1/; s/^menuentry \"([^\"]+)\".*/\1/")"
if [[ -z "$WIN_ENTRY" ]]; then
  echo "Entry Windows non trovata in /boot/grub2/grub.cfg, rigenero con grub2-mkconfig..."
  grub2-mkconfig -o /boot/grub2/grub.cfg
  WIN_ENTRY="$(grep -E "^menuentry " /boot/grub2/grub.cfg | grep -i windows | head -n 1 | sed -E "s/^menuentry '([^']+)'.*/\1/; s/^menuentry \"([^\"]+)\".*/\1/")"
fi

if [[ -z "$WIN_ENTRY" ]]; then
  echo "ATTENZIONE: impossibile trovare una entry Windows in /boot/grub2/grub.cfg." >&2
  echo "Controlla che os-prober sia installato e abilitato." >&2
  exit 1
fi

echo "Imposto default GRUB a: $WIN_ENTRY"
grub2-set-default "$WIN_ENTRY"

echo
echo "=== 5. Verifica finale ==="
echo "--- /boot/loader/entries/fedora-strata-ai.conf ---"
cat /boot/loader/entries/fedora-strata-ai.conf
echo "--- grub2-editenv list ---"
grub2-editenv list
echo "--- strata.target ---"
cat /etc/systemd/system/strata.target
echo "FATTO!"
