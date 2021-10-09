#!/usr/bin/bash -x
export challenge=openasr21
export language=farsi
export phase=dev
export model=6313
export release=001
export maxduration=8
export stage=../NIST
export samplerate=16000
/bin/rm -rf stm ship
date > start_dev.txt
python translator.py $stage $samplerate $challenge $language $phase $model $release $maxduration 
date > finish_dev.txt
python pred_pickles_to_shipper.py $stage $samplerate $challenge $language $phase $model $release $maxduration 

# run_scoring.py $stage $samplerate $challenge $language $phase $model $release $maxduration 
# wer_assessment_by_sizes.py $model $language

cat start_dev.txt
cat finish_dev.txt

ls -ltr ship
