#!/usr/bin/bash -x
export challenge=openasr21
export language=farsi
export phase=dev
export model=6168
export release=dev_$model
export maxduration=3
export stage=../NIST
export samplerate=16000
date > start_dev.txt
python translator.py $stage $samplerate $challenge $language $phase $model $release $maxduration 
date > finish_dev.txt
python pred_pickles_to_shipper.py $stage $samplerate $challenge $language $phase $model $release $maxduration 
#python run_scoring.py $language ${phase} ${release}
