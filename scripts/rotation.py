#!/usr/bin/env python3
"""Which look does the next episode get? A small registry for series that are rendered or shot in a repeatable way.

A look is three things that change the whole frame: the set (background), the framing and the camera side.
For each account the script hands out the combination that account has used least and longest ago, and remembers it,
so one episode always gets the same answer and two accounts with translations of one series each walk their own circle.

  rotation.py init   --sets kitchen,garage,roof,park [--framings waist,wide,close] [--sides 2]
  rotation.py add    --sets beach,office                     more sets later
  rotation.py next   --account ru --episode ep101            prints {"set": .., "framing": .., "side": ..}
  rotation.py refuse --account ru --episode ep101 [--why ..] this set looked bad in this episode: give it another one
  rotation.py stock  --account ru                            how many unused combinations are left
  rotation.py off    --set garage [--why ..]                 take a set out of the rotation for everyone

Order of use: every set in the first framing, then every set in the second framing, and so on; the second camera side
comes last, after every set and framing from the usual side. A set refused by two different episodes is switched off.
Files live in ~/.reels-uniqueness/rotation/ (change with --store or REELS_UNIQ_STORE).
"""
import argparse
import json
import os
import sys
import time


def root(args):
    d = os.path.join(os.path.expanduser(args.store or os.environ.get("REELS_UNIQ_STORE") or "~/.reels-uniqueness"), "rotation")
    os.makedirs(d, exist_ok=True)
    return d


def load(args, name, default):
    try:
        return json.load(open(os.path.join(root(args), name)))
    except Exception:
        return default


def dump(args, name, data):
    path = os.path.join(root(args), name)
    json.dump(data, open(path + ".tmp", "w"), ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


def pool(args):
    p = load(args, "pool.json", None)
    if not p:
        print("No pool yet. Start with: rotation.py init --sets a,b,c", file=sys.stderr)
        sys.exit(2)
    return p


def active_sets(p):
    return [s for s in p["sets"] if s not in p.get("off", {})]


def pick(args, p, reg, account, episode, avoid=()):
    used = [v for k, v in reg.items() if k.split("|", 1)[0] == account]
    count, last = {}, {}
    for v in used:
        key = (v["set"], v["framing"], v["side"])
        count[key] = count.get(key, 0) + 1
        last[key] = max(last.get(key, 0), v.get("at", 0))
    sets = [s for s in active_sets(p) if s not in avoid] or active_sets(p)
    if not sets:
        print("Every set is switched off. Add sets: rotation.py add --sets ...", file=sys.stderr)
        sys.exit(2)
    options = [(s, f, sd) for sd in range(p["sides"]) for f in p["framings"] for s in sets]
    order = lambda o: (count.get(o, 0), o[2], p["framings"].index(o[1]), last.get(o, 0), p["sets"].index(o[0]))
    s, f, sd = min(options, key=order)
    return {"set": s, "framing": f, "side": sd, "at": time.time()}


def cmd_init(args):
    if load(args, "pool.json", None) and not args.force:
        print("A pool already exists. Use `add` for more sets, or --force to start over (the usage history stays).", file=sys.stderr)
        sys.exit(2)
    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    framings = [s.strip() for s in args.framings.split(",") if s.strip()]
    dump(args, "pool.json", {"sets": sets, "framings": framings, "sides": args.sides, "off": {}})
    print(f"pool: {len(sets)} sets x {len(framings)} framings x {args.sides} sides = {len(sets) * len(framings) * args.sides} looks")


def cmd_add(args):
    p = pool(args)
    new = [s.strip() for s in args.sets.split(",") if s.strip() and s.strip() not in p["sets"]]
    p["sets"] += new
    dump(args, "pool.json", p)
    print(f"added {len(new)}, pool now {len(active_sets(p))} active sets")


def cmd_next(args):
    p, reg = pool(args), load(args, "assigned.json", {})
    key = f"{args.account}|{args.episode}"
    if key not in reg or reg[key]["set"] in p.get("off", {}):
        reg[key] = pick(args, p, reg, args.account, args.episode)
        dump(args, "assigned.json", reg)
    a = reg[key]
    print(json.dumps({"set": a["set"], "framing": a["framing"], "side": a["side"]}, ensure_ascii=False))


def cmd_refuse(args):
    p, reg = pool(args), load(args, "assigned.json", {})
    key = f"{args.account}|{args.episode}"
    if key not in reg:
        print("this episode has no look yet", file=sys.stderr)
        sys.exit(2)
    bad = reg[key]["set"]
    fails = p.setdefault("fails", {})
    eps = fails.setdefault(bad, [])
    if args.episode not in eps:
        eps.append(args.episode)
    if len(eps) >= 2 and bad not in p.setdefault("off", {}):
        p["off"][bad] = args.why or "refused by two episodes"
        print(f"set {bad} is switched off: refused by {len(eps)} episodes", file=sys.stderr)
    dump(args, "pool.json", p)
    avoid = [s for s, e in fails.items() if args.episode in e]
    del reg[key]
    reg[key] = pick(args, p, reg, args.account, args.episode, avoid=avoid)
    dump(args, "assigned.json", reg)
    a = reg[key]
    print(json.dumps({"set": a["set"], "framing": a["framing"], "side": a["side"]}, ensure_ascii=False))


def cmd_stock(args):
    p, reg = pool(args), load(args, "assigned.json", {})
    total = len(active_sets(p)) * len(p["framings"]) * p["sides"]
    used = {(v["set"], v["framing"], v["side"]) for k, v in reg.items() if k.split("|", 1)[0] == args.account and v["set"] not in p.get("off", {})}
    print(json.dumps({"unused": total - len(used), "total": total, "sets": len(active_sets(p)), "off": p.get("off", {})}, ensure_ascii=False))


def cmd_off(args):
    p = pool(args)
    p.setdefault("off", {})[args.set] = args.why or "switched off by hand"
    dump(args, "pool.json", p)
    print(f"{args.set} is off, {len(active_sets(p))} active sets left")


def main():
    ap = argparse.ArgumentParser(description="Look rotation: set x framing x camera side, least used first")
    ap.add_argument("--store", help="folder, default ~/.reels-uniqueness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--sets", required=True); p.add_argument("--framings", default="waist,wide,close")
    p.add_argument("--sides", type=int, default=2); p.add_argument("--force", action="store_true"); p.set_defaults(fn=cmd_init)
    p = sub.add_parser("add"); p.add_argument("--sets", required=True); p.set_defaults(fn=cmd_add)
    for name, fn in (("next", cmd_next), ("refuse", cmd_refuse)):
        p = sub.add_parser(name); p.add_argument("--account", required=True); p.add_argument("--episode", required=True)
        if name == "refuse":
            p.add_argument("--why")
        p.set_defaults(fn=fn)
    p = sub.add_parser("stock"); p.add_argument("--account", required=True); p.set_defaults(fn=cmd_stock)
    p = sub.add_parser("off"); p.add_argument("--set", required=True); p.add_argument("--why"); p.set_defaults(fn=cmd_off)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
