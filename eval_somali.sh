#!/usr/bin/bash
export challenge=openasr21
export language=somali
export model=932
export stage=../NIST
export samplerate=16000
export phase=eval
date
asr_with_timecode.py $stage $samplerate $challenge $language $phase $model
date
