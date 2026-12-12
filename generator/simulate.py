import argparse
import random
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from generate import ROOT, BKM, generate, load, parse_history


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--start', type=date.fromisoformat, required=True)
    p.add_argument('--days', type=int, default=365)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    rng = random.Random(a.seed)
    fleet = {v for v,x in load(a.root,'vehicles.json')['vehicles'].items() if x.get('working') is True}
    overrides = {}
    counts = defaultdict(Counter)
    reserves = Counter()
    streak = Counter()
    maximum = Counter()
    for i in range(a.days):
        d = a.start + timedelta(days=i)
        text = generate(a.root,d,rng,overrides)
        overrides[d] = text
        worked, active = parse_history(text)
        kind = 'weekend' if d.weekday()>=5 else 'weekday'
        reserves[kind,len((fleet-worked)&BKM)] += 1
        for v in fleet:
            streak[v] = streak[v]+1 if v in worked else 0
            maximum[v] = max(maximum[v],streak[v])
            counts[v][active[v][0] if v in active else 'reserve'] += 1
    print('BKM reserve distribution:',dict(reserves))
    for v in sorted(fleet): print(v,dict(counts[v]),'max work streak:',maximum[v])
    print(f'Validated {a.days} schedules; no files written.')

if __name__ == '__main__': main()
