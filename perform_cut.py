def perform_cut(regions, cut):
    new_regions = []
    silence_start, silence_end = cut
    silence_length = silence_end - silence_start
    for x,y in regions:
        if x <= silence_start and silence_end <= y:
            if silence_length > 1:  # Long silence, greater than 1 second
                new_regions.extend([(x,silence_start+0.5), (silence_end-0.5,y)])
            else:
                cut = (silence_end+silence_start)/2
                new_regions.extend([(x,cut), (cut,y)])
        else:
            new_regions.append((x,y))
    return new_regions
