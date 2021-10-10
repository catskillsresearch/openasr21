def perform_cut(regions, cut):
    new_regions = []
    for x,y in regions:
        if x <= cut <= y:
            new_regions.extend([(x,cut), (cut,y)])
        else:
            new_regions.append((x,y))
    return new_regions
