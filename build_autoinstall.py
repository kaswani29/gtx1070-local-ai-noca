#!/usr/bin/env python3
import os
import sys
import json
from pathlib import Path

USB_ROOT = Path(os.environ.get("USB_ROOT", "/Volumes/UBUNTUGPU"))
WIFI_ENV = Path(os.environ.get("WIFI_ENV", Path(__file__).parent / "wifi.env"))
SSH_PUB_KEY_PATH = Path(os.environ.get("SSH_PUB_KEY", Path.home() / ".ssh/id_ed25519_ubuntu_gpu.pub"))
# Override with: mkpasswd -m sha-512 <your-local-console-password>
PASSWORD_HASH = os.environ.get("UBUNTU_PASSWORD_HASH", "REPLACE_WITH_SHA512_PASSWORD_HASH")


def parse_wifi_env():
    ssid = ""
    password = ""
    if WIFI_ENV.exists():
        for raw in WIFI_ENV.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            if k == "WIFI_SSID":
                ssid = v
            elif k == "WIFI_PASSWORD":
                password = v
    return ssid, password


def yaml_quote(s: str) -> str:
    return json.dumps(s)


def build_user_data(ssid: str, password: str, ssh_pub_key: str, shutdown_mode: str = "poweroff") -> str:
    if shutdown_mode not in ("poweroff", "reboot"):
        raise ValueError(f"shutdown_mode must be 'poweroff' or 'reboot', got {shutdown_mode!r}")
    wifi_block = ""
    if ssid:
        ap_block = f"          {yaml_quote(ssid)}:\n"
        if password:
            ap_block += f"            password: {yaml_quote(password)}\n"
        else:
            ap_block += "            {}\n"
        wifi_block = (
            "    wifis:\n"
            "      any-wifi:\n"
            "        match:\n"
            '          name: "wl*"\n'
            "        dhcp4: true\n"
            "        optional: true\n"
            "        access-points:\n"
            f"{ap_block}"
        )

    mdns_unit = (
        "[Unit]\\n"
        "Description=Enable mDNS on all network interfaces\\n"
        "After=network-online.target systemd-resolved.service\\n"
        "Wants=network-online.target\\n\\n"
        "[Service]\\n"
        "Type=oneshot\\n"
        'ExecStart=/bin/bash -c "for i in /sys/class/net/*; do iface=$(basename $i); [ $iface = lo ] && continue; /usr/bin/resolvectl mdns $iface yes || true; done"\\n\\n'
        "[Install]\\n"
        "WantedBy=multi-user.target\\n"
    )
    late_cmds = [
        "echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /target/etc/sudoers.d/90-ubuntu-nopasswd",
        "chmod 440 /target/etc/sudoers.d/90-ubuntu-nopasswd",
        "mkdir -p /target/etc/systemd/resolved.conf.d",
        "printf '[Resolve]\\nMulticastDNS=yes\\n' > /target/etc/systemd/resolved.conf.d/mdns.conf",
        f"printf '{mdns_unit}' > /target/etc/systemd/system/ubuntu-gpu-mdns.service",
        "curtin in-target -- systemctl enable ssh ubuntu-gpu-mdns.service",
        "curtin in-target -- systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target",
        "curtin in-target -- bash -c 'apt-get update && apt-get install -y avahi-daemon || true'",
    ]
    late_cmds_yaml = "\n".join(f"    - {json.dumps(c)}" for c in late_cmds)

    return f"""#cloud-config
autoinstall:
  version: 1
  interactive-sections: []
  locale: en_US.UTF-8
  keyboard:
    layout: us
  source:
    id: ubuntu-server
  updates: security
  identity:
    hostname: ubuntu-gpu
    username: ubuntu
    password: {yaml_quote(PASSWORD_HASH)}
  ssh:
    install-server: true
    allow-pw: false
    authorized-keys:
      - {yaml_quote(ssh_pub_key)}
  network:
    version: 2
    ethernets:
      any-eth:
        match:
          name: "en*"
        dhcp4: true
        link-local: [ipv4, ipv6]
        optional: true
{wifi_block}  storage:
    layout:
      name: direct
  packages:
    - openssh-server
    - wpasupplicant
    - wireless-regdb
  late-commands:
{late_cmds_yaml}
  shutdown: {shutdown_mode}
"""


GRUB_CFG = """set timeout=5
set default=0

loadfont unicode

set menu_color_normal=white/black
set menu_color_highlight=black/light-gray

menuentry "Autoinstall Ubuntu 24.04.5 Server (Headless GPU)" {
	set gfxpayload=keep
	linux	/casper/vmlinuz autoinstall noprompt "ds=nocloud;s=/cdrom/nocloud/" ---
	initrd	/casper/initrd
}
menuentry "Try or Install Ubuntu Server (Manual)" {
	set gfxpayload=keep
	linux	/casper/vmlinuz  ---
	initrd	/casper/initrd
}
menuentry "Ubuntu Server with the HWE kernel" {
	set gfxpayload=keep
	linux	/casper/hwe-vmlinuz  ---
	initrd	/casper/hwe-initrd
}
grub_platform
if [ "$grub_platform" = "efi" ]; then
menuentry 'Boot from next volume' {
	exit 1
}
menuentry 'UEFI Firmware Settings' {
	fwsetup
}
else
menuentry 'Test memory' {
	linux16 /boot/memtest86+x64.bin
}
fi
"""


def main():
    if not USB_ROOT.exists():
        print(f"ERROR: {USB_ROOT} is not mounted", file=sys.stderr)
        sys.exit(1)

    if not SSH_PUB_KEY_PATH.exists():
        print(f"ERROR: SSH public key not found at {SSH_PUB_KEY_PATH}", file=sys.stderr)
        sys.exit(1)
    ssh_pub_key = SSH_PUB_KEY_PATH.read_text().strip()

    if PASSWORD_HASH == "REPLACE_WITH_SHA512_PASSWORD_HASH":
        print("WARNING: UBUNTU_PASSWORD_HASH is unset; local console password will be unusable.", file=sys.stderr)

    ssid, password = parse_wifi_env()
    shutdown_mode = sys.argv[1] if len(sys.argv) > 1 else "poweroff"
    if shutdown_mode not in ("poweroff", "reboot"):
        print(f"ERROR: shutdown_mode must be 'poweroff' or 'reboot', got {shutdown_mode!r}", file=sys.stderr)
        sys.exit(2)

    grub_dir = USB_ROOT / "boot/grub"
    if not grub_dir.is_dir():
        print(f"ERROR: {grub_dir} not found; verify {USB_ROOT} is a mounted Ubuntu ISO USB", file=sys.stderr)
        sys.exit(1)

    nocloud = USB_ROOT / "nocloud"
    nocloud.mkdir(parents=True, exist_ok=True)

    user_data = build_user_data(ssid, password, ssh_pub_key, shutdown_mode=shutdown_mode)

    # Validate YAML if PyYAML is available
    try:
        import yaml
        parsed = yaml.safe_load(user_data)
        assert isinstance(parsed, dict) and "autoinstall" in parsed
        print("YAML validation: OK (PyYAML)")
    except ImportError:
        print("YAML validation: PyYAML not installed, skipped")

    for target, content, mode in (
        (nocloud / "user-data", user_data, 0o600),
        (nocloud / "meta-data", "", 0o644),
        (grub_dir / "grub.cfg", GRUB_CFG, 0o644),
    ):
        if target.is_symlink():
            print(f"ERROR: refusing to write through symlink: {target}", file=sys.stderr)
            sys.exit(1)
        target.write_text(content, encoding="utf-8")
        try:
            os.chmod(target, mode)
        except OSError:
            pass

    print(f"Wrote {nocloud / 'user-data'} (Wi-Fi configured: {bool(ssid)}, shutdown: {shutdown_mode})")
    print(f"Wrote {USB_ROOT / 'boot/grub/grub.cfg'}")


if __name__ == "__main__":
    main()
