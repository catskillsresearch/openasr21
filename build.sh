#!/usr/bin/bash
export challenge=openasr21
export language=farsi
#export model=10276
export model=10166
export stage=../NIST
export samplerate=16000
#declare -a phases=("build" "dev")
declare -a phases=("dev")
#declare -a phases=("build")

for phase in "${phases[@]}" 
do
    export phase
    experiment.sh
done
