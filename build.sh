#!/usr/bin/bash -x
export challenge=openasr21
export language=farsi
export phase=build
export model=10106
export maxduration=12
export stage=../NIST
export samplerate=16000
declare -a methods=("gold" "split_to_12_seconds" "coalesce_to_12_seconds")
declare -a phases=("build" "dev")

for phase in "${phases[@]}" 
do

for segmentation_method in "${methods[@]}"
do
    segments_translator.py $stage $samplerate $challenge $language $phase $model $maxduration $segmentation_method
    pred_pickles_to_shipper.py $stage $samplerate $challenge $language $phase $model $maxduration $segmentation_method
    run_scoring.py $language $phase $model $segmentation_method
    #wer_assessment_by_sizes.py $model $language
done

done
