#!/bin/bash
# one-shot HL-225 driver fix — stages 3-6 of install-gaudi2.sh, verbatim patch code
# (re-apply SerDes patches to habanalabs-1.24.1-482, set nic_ports_ext_mask=0,
#  dkms rebuild, reload modules). Run as root on the card host.
set -o pipefail

VER=1.24.1-482
KVER=$(uname -r)
CN=/usr/src/habanalabs-$VER/drivers/accel/habanalabs/gaudi2/gaudi2_cn.c
[ -f "$CN" ] || { echo "FATAL: no $CN"; exit 1; }

echo "=== 1/4 patching $CN ==="
python3 - "$CN" <<'PYEOF'
import sys, os, shutil
CN = sys.argv[1]
bak = CN + ".ORIG"
if not os.path.exists(bak):
    shutil.copy2(CN, bak); print("  [backup] " + bak)
with open(CN, "rb") as f:
    t = f.read().decode("utf-8", errors="surrogateescape")
orig = t

P12_OLD = ("\tdefault:\n"
           "\t\thdev->asic_prop.server_type = HL_SERVER_TYPE_UNKNOWN;\n"
           "\n"
           "\t\t/* SW-169172: For HLS3 setup don't fail device init on invalid serdes_type. */\n"
           "\t\tif (get_from_fw && hdev->gaudi2_setup_type != GAUDI2_SETUP_TYPE_HLS3) {\n"
           "\t\t\thl_err(hdev, \"bad SerDes type %d\\n\", serdes_type);\n"
           "\t\t\treturn -EFAULT;\n"
           "\t\t}\n")
P12_NEW = ("\tdefault:\n"
           "\t\thdev->asic_prop.server_type = HL_SERVER_GAUDI2_HLS2; /*PATCHED*/\n"
           "\n"
           "\t\t/* SW-169172: For HLS3 setup don't fail device init on invalid serdes_type. */\n"
           "\t\tif (get_from_fw && hdev->gaudi2_setup_type != GAUDI2_SETUP_TYPE_HLS3) {\n"
           "\t\t\thl_err(hdev, \"bad SerDes type %d\\n\", serdes_type);\n"
           "\t\t\tdev_warn(hdev->dev, \"PATCHED-ignore-bad-serdes\");\n"
           "\t\t}\n")
P3_OLD = ("\t\t} else {\n"
          "\t\t\thdev->cn.ports_mask &= cn_cpucp_info->link_mask[0];\n"
          "\t\t\thdev->cn.ports_ext_mask &= cn_cpucp_info->link_ext_mask[0];\n"
          "\t\t\thdev->cn.auto_neg_mask &= cn_cpucp_info->auto_neg_mask[0];\n"
          "\t\t}\n")
P3_NEW = ("\t\t} else {\n"
          "\t\t\tif (cn_cpucp_info->link_mask[0]) {\n"
          "\t\t\t\thdev->cn.ports_mask &= cn_cpucp_info->link_mask[0];\n"
          "\t\t\t\thdev->cn.ports_ext_mask &= cn_cpucp_info->link_ext_mask[0];\n"
          "\t\t\t\thdev->cn.auto_neg_mask &= cn_cpucp_info->auto_neg_mask[0];\n"
          "\t\t\t} else {\n"
          "\t\t\t\tdev_warn(hdev->dev,\n"
          "\t\t\t\t\t\"PATCHED: FW link_mask=0, keeping ports_mask=0x%llx\",\n"
          "\t\t\t\t\t(unsigned long long)hdev->cn.ports_mask);\n"
          "\t\t\t}\n"
          "\t\t}\n")

if "/*PATCHED*/" in t:
    print("  patch 1+2 already present")
elif t.count(P12_OLD) == 1:
    t = t.replace(P12_OLD, P12_NEW, 1); print("  patch 1+2 APPLIED")
else:
    print("  patch 1+2 PATTERN NOT FOUND count=%d" % t.count(P12_OLD)); sys.exit(1)

if "PATCHED: FW link_mask=0" in t:
    print("  patch 3 already present")
else:
    idx = t.rfind(P3_OLD)
    if idx >= 0:
        t = t[:idx] + P3_NEW + t[idx+len(P3_OLD):]; print("  patch 3 APPLIED")
    else:
        print("  patch 3 PATTERN NOT FOUND"); sys.exit(1)

if t != orig:
    with open(CN, "wb") as f:
        f.write(t.encode("utf-8", errors="surrogateescape"))
    print("  [written]")

with open(CN, "rb") as f:
    c = f.read().decode("utf-8", errors="surrogateescape")
print("  verify: PATCHED markers=%d (want 3)" % c.count("PATCHED"))
print("  verify: server_type fixed=%s" % ("yes" if "HL_SERVER_GAUDI2_HLS2" in c else "no"))
print("  verify: no return -EFAULT=%s" % ("yes" if "return -EFAULT" not in c else "no"))
PYEOF
[ $? -eq 0 ] || exit 1

echo "=== 2/4 module params ==="
echo "options habanalabs nic_ports_ext_mask=0" > /etc/modprobe.d/habanalabs-options.conf
cat /etc/modprobe.d/habanalabs-options.conf

echo "=== 3/4 dkms rebuild ==="
dkms remove habanalabs/$VER -k "$KVER" --force >/dev/null 2>&1 || true
dkms build habanalabs/$VER -k "$KVER" --force || { echo "dkms build FAILED"; exit 1; }
dkms install habanalabs/$VER -k "$KVER" || { echo "dkms install FAILED"; exit 1; }
KO=$(find /var/lib/dkms/habanalabs -name 'habanalabs.ko*' 2>/dev/null | head -1)
[ -f "$KO" ] && SZ=$(stat -c%s "$KO") || SZ=0
echo "  module: $KO ($SZ bytes)"
NP=0
if [ "$SZ" -gt 10000 ]; then
    case "$KO" in
        *.zst) NP=$(zstd -dc "$KO" 2>/dev/null | strings | grep -c PATCHED) ;;
        *)     NP=$(strings "$KO" | grep -c PATCHED) ;;
    esac
fi
echo "  PATCHED strings in module: $NP"
[ "$NP" -ge 2 ] || { echo "FATAL: module built without patches"; exit 1; }

echo "=== 4/4 reload (fw load ~50s) ==="
for m in habanalabs_ib habanalabs_en habanalabs_cn habanalabs habanalabs_compat; do
    rmmod "$m" 2>/dev/null || true
done
modprobe habanalabs_compat 2>/dev/null || true
modprobe habanalabs_cn  2>/dev/null || true
modprobe habanalabs_en  2>/dev/null || true
modprobe habanalabs_ib  2>/dev/null || true
modprobe habanalabs || { echo "modprobe habanalabs FAILED"; dmesg | tail -5; exit 1; }
sleep 50
dmesg | grep -iE "PATCHED|Found GAUDI2|NOT usable|bad SerDes" | tail -6
ls /dev/accel/
echo "DONE"
