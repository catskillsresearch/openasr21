#!/usr/bin/bash -x
export challenge=openasr21
export language=farsi
export phase=dev
export model=10107
export maxduration=12
export stage=../NIST
export samplerate=16000
export segmentation_method=gold

export segmentation_method=gold
#export segmentation_method=split_to_12_seconds
#export segmentation_method=segments_coalesce_to_12_seconds

segments_translator.py $stage $samplerate $challenge $language $phase $model $maxduration $segmentation_method
pred_pickles_to_shipper.py $stage $samplerate $challenge $language $phase $model $maxduration $segmentation_method
run_scoring.py $language $phase $model $segmentation_method
#wer_assessment_by_sizes.py $model $language


