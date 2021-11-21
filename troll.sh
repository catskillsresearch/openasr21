#!/usr/bin/bash
export challenge=openasr21
export stage=../NIST
export samplerate=16000
phase='build'

troll.py $stage $samplerate $challenge farsi $phase
troll.py $stage $samplerate $challenge somali $phase
