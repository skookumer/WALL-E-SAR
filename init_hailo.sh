#!/usr/bin/env bash
# Usage: ./setup_hailo.sh update | install | verify
set -euo pipefail
CONFIG=/boot/firmware/config.txt

case "${1:-}" in
  update)
    sudo apt update
    sudo apt full-upgrade -y
    sudo rpi-eeprom-update -a
    # PCIe Gen 3 (harmless if already on)
    grep -q '^dtparam=pciex1_gen=3' "$CONFIG" || \
      echo 'dtparam=pciex1_gen=3' | sudo tee -a "$CONFIG"
    echo "Rebooting in 3s. Afterwards run: $0 install"
    sleep 3; sudo reboot
    ;;
  install)
    sudo apt install -y dkms
    sudo apt install -y hailo-all
    echo "Rebooting in 3s. Afterwards run: $0 verify"
    sleep 3; sudo reboot
    ;;
  verify)
    lspci | grep -i hailo || echo "WARNING: no Hailo device on PCIe"
    hailortcli scan
    hailortcli fw-control identify
    dpkg -l | grep -i hailo
    python3 -c "import hailo_platform; print('hailo_platform import OK')"
    vcgencmd get_throttled     # want throttled=0x0
    ;;
  *)
    echo "usage: $0 {update|install|verify}"; exit 1
    ;;
esac