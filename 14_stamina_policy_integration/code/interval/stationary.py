from metrics import *


@njit(cache=True, parallel=True, fastmath=True)
def update(v, ev, tab, nxt, off, act, pen, prob, turn):
    m = tab.shape[0]
    for ix in prange(4096 * m):
        h = ix % 4096
        s = ix // 4096
        k = h + 4096 * turn
        tmp = np.zeros(8)
        if turn == 1:
            tmp[:] = -10.0
        for e in range(off[k], off[k + 1]):
            a = act[e]
            val = tab[s, e, 0] + tab[s, e, 1] * v[nxt[s, e]]
            if turn == 1:
                tmp[a // 16] = max(tmp[a // 16], val)
            else:
                for j in range(8):
                    tmp[j] += prob[h % 256, a, j] * val
        for j in range(8):
            if turn == 1:
                best = -10.0
                for t in range(8):
                    best = max(best, tmp[t] - pen[h % 16, j, t])
                ev[s * 65536 + j * 4096 + h] = best
            else:
                ev[s * 65536 + (j + 8) * 4096 + h] = tmp[j]
