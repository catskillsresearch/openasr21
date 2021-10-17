#!/usr/bin/bash -x
export pdir=worksfornist
mkdir -p $pdir
export recording=MATERIAL_OP2-3S-BUILD_33993_20170906_000013_inLine
cp ./stms/farsi/build/MATERIAL_OP2-3S-BUILD_33993_20170906_000013_inLine.stm $pdir/.
OpenASR_generate_ctm_file.py -f $pdir/$recording.stm -o $pdir
../SCTK/bin/sclite -r $pdir/$recording.stm stm -h $pdir/$recording.ctm ctm -F -D -O $pdir -o sum rsum pralign prf -e utf-8
cat $pdir/MATERIAL_OP2-3S-BUILD_33993_20170906_000013_inLine.ctm.sys
