#!/usr/bin/env bash
# Enables automatic VPS + VTX OSD startup on Raspberry Pi boot via systemd.
set -euo pipefail

if [ "$EUID" -ne 0 ]; then
    echo "Please run as root: sudo ./packaging/enable_autostart.sh"
    exit 1
fi

TARGET_USER="${SUDO_USER:-admin}"
VPS_DIR="/home/${TARGET_USER}/VPS"
PROFILE="${1:-pi4}"

case "${PROFILE}" in
    pi4) CFG_FILE="${VPS_DIR}/config/pi4_imx296.yaml" ;;
    pi5) CFG_FILE="${VPS_DIR}/config/pi5_imx296.yaml" ;;
    generic) CFG_FILE="${VPS_DIR}/config/generic_linux_imx296.yaml" ;;
    *)
        echo "Unknown profile '${PROFILE}'. Expected: pi4 | pi5 | generic"
        exit 1
        ;;
esac

usermod -aG dialout,video,render "${TARGET_USER}" || true
cat > /etc/sudoers.d/vps-poweroff <<EOF
${TARGET_USER} ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff, /bin/systemctl poweroff, /usr/sbin/poweroff, /sbin/poweroff
EOF
chmod 0440 /etc/sudoers.d/vps-poweroff
visudo -cf /etc/sudoers.d/vps-poweroff

cp "${VPS_DIR}/packaging/vps_pi4.service" /etc/systemd/system/vps.service
sed -i "s|/home/admin/VPS|${VPS_DIR}|g; s|User=admin|User=${TARGET_USER}|g; s|/home/${TARGET_USER}/VPS/config/pi4_imx296.yaml|${CFG_FILE}|g" /etc/systemd/system/vps.service

systemctl daemon-reload
systemctl enable vps.service
systemctl restart vps.service
systemctl status vps.service --no-pager

