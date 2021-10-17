#!/usr/bin/bash -x
mkdir -p problem
export recording=MATERIAL_OP2-3S-BUILD_33993_20170906_000013_inLine
cp stm/farsi/build/10037/$recording.stm problem/.
OpenASR_generate_ctm_file.py -f problem/$recording.stm -o problem
../SCTK/bin/sclite -r problem/$recording.stm stm -h problem/$recording.ctm ctm -F -D -O problem -o sum rsum pralign prf -e utf-8
cat problem/MATERIAL_OP2-3S-BUILD_33993_20170906_000013_inLine.ctm.sys
