from solver import *
import gc


def train_full(d, name, args):
    t0 = time.time()
    tab = risk(d, *args)
    ht = packed(d, tab)
    print(name, args, "case", case(tab), case(tab, (11, 13, 16, 7, 3, 0)), flush=True)
    p = solve(d, ht)
    err = residual(d, p, tab, ht)
    np.save(save / f"{name}.npy", p.v)
    receipt = dict(
        name=name, args=args, residual=err, seconds=time.time() - t0, sha256=sha(save / f"{name}.npy")
    )
    (save / f"{name}.json").write_text(json.dumps(receipt))
    print(receipt, flush=True)


if __name__ == "__main__":
    set_num_threads(8)
    d = ready("M0")
    for s in sys.argv[1:]:
        name, kind, *args = s.split(":")
        train_full(d, name, [kind, *map(float, args)])
        gc.collect()
