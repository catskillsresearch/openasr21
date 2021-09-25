def duplicate_to (L, n):
    m = len(L)
    R = []
    while len(R) < n:
        R.extend(L)
    return R[0:n]
