def halve_split(S):
    if len(S) == 1:
        return S
    T = []
    n = len(S)
    for i in range(0,n,2):
        (t0,(s0,e0)) = S[i]
        try:
            (t1,(s1,e1)) = S[i+1]
            t = f"{t0} {t1}"
            T.append((t, (s0,e1)))
        except:
           T.append(S[-1])
    return T
