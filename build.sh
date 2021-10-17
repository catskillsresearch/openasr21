#!/usr/bin/bash -x
export challenge=openasr21
export language=farsi
export phase=build
export model=10106
export maxduration=12
export stage=../NIST
export samplerate=16000

#segments_translator.py $stage $samplerate $challenge $language $phase $model $maxduration 
#pred_pickles_to_shipper.py $stage $samplerate $challenge $language $phase $model $maxduration 
run_scoring.py $language $phase $model
#wer_assessment_by_sizes.py $model $language
