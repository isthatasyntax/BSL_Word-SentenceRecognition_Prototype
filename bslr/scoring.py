import numpy as np


def align(target, got):
    # edit distance; returns (substitutions, insertions, deletions, aligned pairs)
    n, m = len(target), len(got)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0], d[0, :] = range(n + 1), range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (target[i - 1] != got[j - 1]))

    i, j, pairs, sub, ins, dele = n, m, [], 0, 0, 0
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (target[i - 1] != got[j - 1]):
            pairs.append((target[i - 1], got[j - 1]))
            sub += target[i - 1] != got[j - 1]
            i, j = i - 1, j - 1
        elif j and d[i, j] == d[i, j - 1] + 1:
            pairs.append(("-", got[j - 1]))
            ins, j = ins + 1, j - 1
        else:
            pairs.append((target[i - 1], "-"))
            dele, i = dele + 1, i - 1
    return int(sub), ins, dele, pairs[::-1]
