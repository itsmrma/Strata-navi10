"""Compares two sets of probabilities on the same tokens, position by position: the reference (llama.cpp) and a candidate (this engine, or llama.cpp set differently).

  python compare.py REFERENCE CANDIDATE [CANDIDATE ...] --noise NOISE

REFERENCE  a folder that llama_logits.py wrote, or one of its .npz files.
CANDIDATE  the same, or the .bin files of `golden --out` or `replay --out`.
NOISE      llama.cpp against itself: the same texts read by llama_logits.py with another --batch. Can be given several times.

KL is the divergence KL(reference || candidate) in nats: 0 when both give every token the same probability. It is taken over the 64 best ids of both sides, with the rest of the
vocabulary as one more entry, so it is never above the exact value. A position belongs to the "model's turn" when the token that follows it was written by the model. The other
positions of a conversation (instructions, tools, questions, tool results) are the "statement": this model never learned to predict them, so they are shown and not judged.
"Loss difference" is the loss of the candidate on the real next token minus the one of the reference: above 0, the candidate predicts the text less well. A .bin only has it where that
token is among the 64 best of either side: nearly everywhere in the model's turn, much less often in the statement. The other positions are left out of this mean.

Exit code: 1 when a ratio to the noise is above 1.5 or when a file cannot be used, 0 otherwise. Without --noise nothing is judged. No graphics card, no model.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

N = 64                                                    # best ids compared on each side
KINDS = ("raw text", "statement", "model's turn")
SPEAKS, SILENT = (4, 8), (1, 2, 3, 5, 7, 17, 36)          # the model writes after [/INST] or [/TOOL_RESULTS], until </s> or the start of another block
BANDS = (0, 512, 2048, 4096, 8192, 1 << 30)               # sparse attention starts at 2,048 tokens
CLEAR = 0.5                                               # nats: the first choice of the reference is at least 1.65 times as likely as the one of the candidate
LIMITS = ((1.5, "accepted, about as close to llama.cpp as llama.cpp is to itself"), (2.5, "to watch: further from llama.cpp than its own noise explains"), (float("inf"), "probably a defect"))
RECORD = np.dtype([("lse", "<f4"), ("ids", "<i4", N), ("logits", "<f4", N), ("at_ref", "<f4", N)])          # one position of a .bin
TOKENIZER = Path(__file__).resolve().parents[1] / "data" / "tokenizer"


def files(path):
    """{name of the text: file} of a folder or of a single file."""
    p = Path(path)
    found = [p] if p.is_file() else list(p.glob("*.npz")) or [x for x in p.glob("*.bin") if not x.name.endswith(".tids.bin")]
    if not found:
        raise SystemExit(f"nothing to compare in {path}")
    return {x.stem: x for x in sorted(found, key=lambda x: (len(x.name), x.name))}          # text-6000 before text-20000


def load(path):
    if path.suffix == ".bin":                             # the engine: a count, then for each position log(sum(exp(logits))), its 64 best ids, their logits, its logits at the ids of the reference
        x = np.fromfile(path, RECORD, offset=4)
        if not len(x) or len(x) != np.fromfile(path, "<i4", 1)[0]:
            raise SystemExit(f"{path} is not complete")
        lse = x["lse"][:, None].astype(np.float64)
        r = dict(ids=None, positions=None, top_ids=x["ids"], top_logp=x["logits"] - lse, ref_logp=x["at_ref"] - lse if x["at_ref"].any() else None, logp_next=None, settings={"engine": path.name})
    else:
        with np.load(path) as z:
            r = dict(ids=z["ids"], positions=z["positions"], top_ids=z["top_ids"], top_logp=z["top_logp"].astype(np.float64), logp_next=z["logp_next"].astype(np.float64),
                     ref_logp=z["ref_logp"].astype(np.float64) if "ref_logp" in z else None, settings=json.loads(str(z["settings"])))
    broken = np.flatnonzero(~np.all([np.isfinite(r[k]).all(1) for k in ("top_logp", "ref_logp") if r[k] is not None], axis=0))
    if len(broken):
        raise SystemExit(f"{path}: {len(broken):,} of its {len(r['top_ids']):,} rows hold NaN or infinity, the first one is row {broken[0]:,}. The engine that wrote it is broken.")
    return r


def kind(ids):
    """The index in KINDS of each position. It is the token that follows which counts, so [/INST] itself already belongs to the model's turn."""
    if not np.isin(ids, SPEAKS).any():
        return np.zeros(len(ids), int)
    k = np.where(np.isin(ids, SPEAKS), 2, np.where(np.isin(ids, SILENT), 1, 0))
    return k[np.maximum.accumulate(np.where(k > 0, np.arange(len(ids)), 0))]


def lookup(ids, logp, wanted):
    """The log-probability of one wanted id per row, NaN where the row does not have it."""
    hit = ids == wanted[:, None]
    return np.where(hit.any(1), np.take_along_axis(logp, hit.argmax(1)[:, None], 1)[:, 0], np.nan)


def measure(a, b, name):
    """The measures at each position both sides have. a: reference, b: candidate."""
    n = len(a["ids"])
    pb = b["positions"] if b["positions"] is not None else np.arange(n - len(b["top_ids"]), n)          # a .bin shorter than the text holds its last positions
    if pb[0] < 0 or b["ids"] is not None and not np.array_equal(a["ids"], b["ids"]):
        raise SystemExit(f"{name}: the two sides did not read the same tokens")
    pos, ia, ib = np.intersect1d(a["positions"], pb, return_indices=True)
    if not len(pos):
        raise SystemExit(f"{name}: no position in common")
    r = dict(pos=pos, kind=kind(a["ids"])[pos], kl=np.zeros(len(pos)), same=np.zeros(len(pos), bool), different=[])
    for o in range(0, len(pos), 1024):
        ja, jb = ia[o:o + 1024], ib[o:o + 1024]
        ida, lpa, idb, lpb = a["top_ids"][ja], a["top_logp"][ja], b["top_ids"][jb], b["top_logp"][jb]
        equal = ida[:, :, None] == idb[:, None, :]                                                      # [position, id of the reference, id of the candidate]
        rank = equal.argmax(2)
        lq = np.take_along_axis(lpb, rank, 1)                                                           # the candidate at the ids of the reference: at the 64 best, it was asked for them
        lq[:, :N] = b["ref_logp"][jb][:, :N]
        used = (np.arange(ida.shape[1]) < N) | (equal.any(2) & (rank < N))                              # the 64 best of either side, where both probabilities are known
        lq = np.where(used, lq, 0)
        p, q = np.where(used, np.exp(lpa), 0), np.where(used, np.exp(lq), 0)
        rest_p, rest_q = np.maximum(1 - p.sum(1), 1e-12), np.maximum(1 - q.sum(1), 1e-12)
        s = slice(o, o + len(ja))
        r["kl"][s] = np.maximum((p * np.where(used, lpa - lq, 0)).sum(1) + rest_p * np.log(rest_p / rest_q), 0)
        r["same"][s] = ida[:, 0] == idb[:, 0]
        for i in np.flatnonzero(ida[:, 0] != idb[:, 0]):
            f = [*np.flatnonzero(ida[i] == idb[i, 0]), -1][0]                                           # -1: not among the ids of the reference, so the margin is at least the one of its last id
            r["different"].append(dict(text=name, position=int(pos[o + i]), reference=int(ida[i, 0]), candidate=int(idb[i, 0]), p=float(np.exp(lpa[i, 0])), q=float(np.exp(lpb[i, 0])),
                                       margin=float(lpa[i, 0] - lpa[i, f])))
    if b["logp_next"] is not None:
        after = b["logp_next"][ib]
    else:                                                                                               # a .bin: looked for among its own best ids, then among those of the reference
        following = np.append(a["ids"][1:], -1)[pos]
        after = lookup(b["top_ids"][ib], b["top_logp"][ib], following)
        after = np.where(np.isfinite(after), after, lookup(a["top_ids"][ia][:, :N], b["ref_logp"][ib], following))
    r["loss"] = a["logp_next"][ia] - after
    return r


def summary(parts):
    c = {k: np.concatenate([x[k] for x in parts]) for k in ("kl", "same", "pos", "kind", "loss")}
    different = [d for x in parts for d in x["different"]]

    def of(m):
        loss = c["loss"][m][np.isfinite(c["loss"][m])]
        return dict(positions=int(m.sum()), same_first=100 * float(c["same"][m].mean()), kl=float(c["kl"][m].mean()), kl_max=float(c["kl"][m].max()), loss=float(loss.mean()) if len(loss) else None)

    everything = np.ones(len(c["kl"]), bool)
    bands = [(x, y, (c["pos"] >= x) & (c["pos"] < y)) for x, y in zip(BANDS, BANDS[1:])]
    return dict(of(everything), different=len(different), clear=sum(d["margin"] >= CLEAR for d in different), kl_median=float(np.median(c["kl"])), kl_p99=float(np.quantile(c["kl"], .99)),
                kinds={KINDS[i]: of(c["kind"] == i) for i in range(3) if (c["kind"] == i).any()},
                bands={f"{x:,} to {y - 1:,}" if y < 1 << 30 else f"{x:,} and after": of(m) for x, y, m in bands if m.any()})


def interval(k, noise, block=64, draws=2000):
    """90 % interval of the ratio of the two means: the text is cut in blocks of 64 positions (neighbours depend on one another), and as many blocks are drawn again and again."""
    m = len(k) // block
    if m < 5:
        return None
    a, b = (x[:m * block].reshape(m, block).sum(1) for x in (k, noise))
    i = np.random.default_rng(0).integers(0, m, (draws, m))
    a, b = a[i].sum(1), b[i].sum(1)
    return [float(x) for x in np.quantile(a / b, (.05, .95))] if b.all() else None                      # no noise at all in a draw: nothing to divide by


def against_noise(parts, noise):
    """The candidate next to the noise, on exactly the same positions, for each kind that can be judged."""
    out = {}
    for i in (0, 2):
        rows = []
        for name, c in parts.items():
            if name in noise:
                _, ic, ib = np.intersect1d(c["pos"], noise[name]["pos"], return_indices=True)
                m = c["kind"][ic] == i
                rows.append([c["kl"][ic][m], noise[name]["kl"][ib][m], c["same"][ic][m], noise[name]["same"][ib][m]])
        k, kn, same, same_n = (np.concatenate(x) for x in zip(*rows)) if rows else [np.zeros(0)] * 4
        if kn.any():                                      # all zero: the same computation to the last bit, nothing to divide by
            ratio = float(k.mean() / kn.mean())
            out[KINDS[i]] = dict(positions=len(k), kl=float(k.mean()), kl_noise=float(kn.mean()), same_first=100 * float(same.mean()), same_first_noise=100 * float(same_n.mean()),
                                 kl_p99=float(np.quantile(k, .99)), kl_p99_noise=float(np.quantile(kn, .99)), kl_max=float(k.max()), kl_max_noise=float(kn.max()),
                                 ratio=ratio, interval=interval(k, kn), verdict=next(v for x, v in LIMITS if ratio <= x))
    return out


def token_text(folder):
    """id -> its text, from the vocab.json that setup.ps1 made; nothing without it."""
    path = Path(folder) / "vocab.json"
    if not path.is_file():
        return lambda i: ""
    vocabulary = {i: t for t, i in json.loads(path.read_text(encoding="utf-8")).items()}
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]                                       # the vocabulary spells the 68 other bytes with the characters from 256 on
    byte = {chr(b): b for b in plain} | {chr(256 + n): b for n, b in enumerate(b for b in range(256) if b not in plain)}
    return lambda i: " " + ascii(bytes(byte.get(c, 63) for c in vocabulary.get(i, "")).decode("utf-8", "replace"))[:20]


def show(s, count, text):
    line = "%-20s %9s  %11s  %15s  %9s %9s %9s %9s  %10s"
    print(line % ("text", "positions", "same first", "other (clearly)", "KL mean", "median", "p99", "max", "loss diff."))
    for name, x in [*s["texts"].items(), ("all", s["total"])]:
        print(line % (name, f"{x['positions']:,}", f"{x['same_first']:.2f} %", f"{x['different']} ({x['clear']})", *(f"{x[k]:.2e}" for k in ("kl", "kl_median", "kl_p99", "kl_max")),
                      "-" if x["loss"] is None else f"{x['loss']:+.5f}"))
    for title, group in (("", s["total"]["kinds"]), ("position ", s["total"]["bands"])):
        for name, x in group.items() if title == "" or len(group) > 1 else ():
            print(f"  {title + name:24s} {x['positions']:>7,} positions: KL {x['kl']:.2e}, max {x['kl_max']:.2e}, same first choice {x['same_first']:.2f} %"
                  + ("" if x["loss"] is None else f", loss difference {x['loss']:+.5f}") + ("   (not judged)" if name == "statement" else ""))
    if s["different"] and count:
        print(f"  other first choice, the clearest first ({min(count, len(s['different']))} of {len(s['different'])}); p: probability in the reference, q: in the candidate")
        for d in s["different"][:count]:
            print(f"    {d['text']:18s} after position {d['position']:>7,}   reference {d['reference']:>6}{text(d['reference'])} p {d['p']:.3f}"
                  f"   candidate {d['candidate']:>6}{text(d['candidate'])} q {d['q']:.3f}   margin {d['margin']:.2f} nat")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("reference")
    a.add_argument("candidates", nargs="+", metavar="candidate")
    a.add_argument("--noise", action="append", default=[], metavar="NOISE", help="llama.cpp with another --batch, on the same texts; can be repeated")
    a.add_argument("--only", default="", metavar="NAME,NAME", help="only these texts")
    a.add_argument("--list", type=int, default=5, metavar="N", help="other first choices to show (default 5)")
    a.add_argument("--tokenizer", default=str(TOKENIZER), metavar="DIR", help="folder with vocab.json, to show the text of the tokens (default: ../data/tokenizer)")
    a.add_argument("--json", default="", metavar="FILE", help="also write every number to this file")
    o = a.parse_intermixed_args()
    only, text = set(filter(None, o.only.split(","))), token_text(o.tokenizer)
    ref = {n: load(f) for n, f in files(o.reference).items() if not only or n in only}
    if any(x["ids"] is None for x in ref.values()):
        a.error("the reference must be a folder that llama_logits.py wrote (.npz)")

    def measures(path):
        found = files(path)
        if len(ref) == len(found) == 1:                   # one file on each side: their names do not matter
            found = dict(zip(ref, found.values()))
        common = {n: load(found[n]) for n in ref if n in found}
        if not common:
            raise SystemExit(f"{path} and {o.reference} have no text in common")
        blind = [n for n, x in common.items() if x["ref_logp"] is None]          # an id missing from the best ones of this side could only be left out, and the KL would look too good
        if blind:
            raise SystemExit(f"{path}: no probabilities at the ids of the reference for {', '.join(blind)}. golden and replay write them with --teacher-dir {o.reference}, "
                             f"llama_logits.py with --reference {o.reference}.")
        return {n: measure(ref[n], x, n) for n, x in common.items()}, next(iter(common.values()))["settings"]

    noises, worst, report = {x: measures(x)[0] for x in o.noise}, 0.0, {}
    for path in o.candidates:
        parts, settings = measures(path)
        s = dict(settings=settings, texts={n: summary([x]) for n, x in parts.items()}, total=summary(list(parts.values())), noise={x: against_noise(parts, y) for x, y in noises.items()},
                 different=sorted((d for x in parts.values() for d in x["different"]), key=lambda d: -d["margin"]))
        report[path] = s
        print(f"\n=== {path} against {o.reference}" + (f"   ({', '.join(f'{k} {v}' for k, v in settings.items() if k in ('batch', 'expert_cache_mib', 'override'))})" if "batch" in settings else ""))
        show(s, o.list, text)
        if len(parts) < len(ref):
            print(f"  not in this candidate, so not compared: {', '.join(n for n in ref if n not in parts)}")
        if not noises:
            print("  no --noise: nothing says whether these numbers are good")
        for x, kinds in s["noise"].items():
            print(f"  against the noise of llama.cpp ({x})" + ("" if kinds else ": nothing to compare, no common position or the same bits"))
            absent, silent = [n for n in parts if n not in noises[x]], [n for n in parts if n in noises[x] and not noises[x][n]["kl"].any()]
            if kinds and absent:
                print(f"    not judged, they are not in this noise: {', '.join(absent)}")
            if kinds and silent:                          # too short for the two batch sizes to differ: the candidate has a distance there, llama.cpp has none
                print(f"    llama.cpp did the same computation twice for {', '.join(silent)}: no noise there, which makes the ratio look worse")
            for k, v in kinds.items():
                worst = max(worst, v["ratio"])
                between = f" (90 % interval {v['interval'][0]:.2f} to {v['interval'][1]:.2f})" if v["interval"] else ""
                print(f"    {k}, {v['positions']:,} positions: KL {v['kl']:.2e}, noise {v['kl_noise']:.2e}; same first choice {v['same_first']:.2f} %, noise {v['same_first_noise']:.2f} %\n"
                      f"    99 % of the positions are below {v['kl_p99']:.2e}, noise {v['kl_p99_noise']:.2e}; the largest KL is {v['kl_max']:.2e}, noise {v['kl_max_noise']:.2e}\n"
                      f"    ratio {v['ratio']:.2f}{between}: {v['verdict']}")
    if o.json:
        Path(o.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return int(worst > LIMITS[0][0])


if __name__ == "__main__":
    sys.exit(main())
