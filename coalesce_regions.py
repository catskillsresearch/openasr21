def coalesce_regions(regions, maxduration):
    coalesced = []
    start,end = regions[0]
    for x,y in regions[1:]:
        if y-start > maxduration:
            coalesced.append((start,end))
            start,end = x,y
        else:
            end=y
    if coalesced[-1] != (start,end):
        coalesced.append((start,end))
    return coalesced
