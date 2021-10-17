#!/usr/bin/bash -x
mkdir -p nist
export recording=MATERIAL_OP2-3S-BUILD_33993_20170906_000013_inLine
cp stms/farsi/build/$recording.stm nist/.
OpenASR_generate_ctm_file.py -f nist/$recording.stm -o nist
../SCTK/bin/sclite -r nist/$recording.stm stm -h nist/$recording.ctm ctm -F -D -O nist -o sum rsum pralign prf -e utf-8
cat nist/MATERIAL_OP2-3S-BUILD_33993_20170906_000013_inLine.ctm.sys
