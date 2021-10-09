#!/usr/bin/bash -x
export challenge=openasr21
export language=farsi
export phase=build
export model=6313
export release=001
export maxduration=14
export stage=../NIST
export samplerate=16000

make_stm_files.py

date > start_build.txt
python translator.py $stage $samplerate $challenge $language $phase $model $release $maxduration 
date > finish_build.txt
python pred_pickles_to_shipper.py $stage $samplerate $challenge $language $phase $model $release $maxduration 

run_scoring.py $stage $samplerate $challenge $language $phase $model $release $maxduration 
# wer_assessment_by_sizes.py $model $language

cat start_build.txt
cat finish_build.txt

ls -ltr ship
