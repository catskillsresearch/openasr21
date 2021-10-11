#!/usr/bin/bash -x
export challenge=openasr21
export language=farsi
export phase=dev
export model=6500
export maxduration=12
export stage=../NIST
export samplerate=16000

#segments_translator.py $stage $samplerate $challenge $language $phase $model $maxduration 
pred_pickles_to_shipper.py $stage $samplerate $challenge $language $phase $model $maxduration 
#ls -ltr ship

#run_scoring.py $stage $samplerate $challenge $language $phase $model $maxduration 
#wer_assessment_by_sizes.py $model $language

