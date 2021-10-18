#!/usr/bin/bash

echo phase $phase method $method stage $stage sr $samplerate ch $challenge la $language mo $model max $maxduration 
segments_translator.py $stage $samplerate $challenge $language $phase $model $maxduration $method
pred_pickles_to_shipper.py $stage $samplerate $challenge $language $phase $model $maxduration $method
run_scoring.py $language $phase $model $method
#wer_assessment_by_sizes.py $model $language
