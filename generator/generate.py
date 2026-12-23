import argparse
import json
import math
import random
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import linear_sum_assignment
from order_rules import parse_orders

ROOT = Path(__file__).resolve().parents[1]
BKM = {f'#{i:03d}' for i in range(1, 26)}


def load(root, name):
    return json.loads((root / name).read_text(encoding='utf-8-sig'))


def path_for(root, day):
    return root / 'schedules' / day.strftime('%Y/%m/%d.txt')


def parse_history(text):
    worked, active = set(), {}
    for line in text.splitlines():
        if ':' not in line:
            continue
        route, tokens = line.split(':', 1)
        route = route.strip().replace('A', 'А')
        slot = 0
        for token in tokens.split():
            if not token.startswith('#'):
                continue
            vehicle = token.rstrip('+-')
            worked.add(vehicle)
            if not token.endswith('+'):
                slot += 1
            if not token.endswith('-'):
                active[vehicle] = (route, slot)
    return worked, active


def history(root, day, days, overrides):
    result = []
    for i in range(1, days + 1):
        d = day - timedelta(days=i)
        p = path_for(root, d)
        result.append(parse_history(overrides[d]) if d in overrides else parse_history(p.read_text(encoding='utf-8-sig')) if p.exists() else None)
    return result


def route_probs(routes, pref, weekend):
    allowed = [r for r in routes if r not in pref.get('forbiddenRoutes', [])]
    configured = pref.get('weekendRoutePreferences', pref.get('routePreferences', {})) if weekend else pref.get('routePreferences', {})
    if not allowed:
        return {}
    others = [r for r in allowed if r not in configured]
    remainder = max(0, 100 - sum(configured.values()))
    weights = {r: configured.get(r, remainder / max(1, len(others))) for r in allowed}
    total = sum(weights.values())
    return {r: w / total if total else 1 / len(allowed) for r, w in weights.items()}


def generate(root, day, rng, overrides=None, orders=None):
    fleet = load(root, 'vehicles.json')['vehicles']
    prefs = load(root, 'generator/preferences.json')
    settings = load(root, 'generator/settings.json')
    all_routes = load(root, 'generator/routes.json')
    if set(prefs) - set(fleet):
        raise ValueError(f'Unknown preference IDs: {set(prefs)-set(fleet)}')
    for v, p in prefs.items():
        for k in ('routePreferences', 'weekendRoutePreferences'):
            w = p.get(k, {})
            if any(not isinstance(x, (int,float)) or not 0 <= x <= 100 for x in w.values()) or sum(w.values()) > 100:
                raise ValueError(f'Invalid probabilities: {v}/{k}')
        for k in ('peakPreference', 'weekendAvoidance'):
            if not 0 <= p.get(k, 0) <= 100:
                raise ValueError(f'Invalid probability: {v}/{k}')
    weekend = day.weekday() >= 5
    kind = 'weekend' if weekend else 'weekday'
    routes = all_routes[kind]
    requested = parse_orders(orders or [], fleet, routes, prefs)
    for v, (r, _) in requested.items():
        p = prefs.get(v, {})
        prefs[v] = {
            **p,
            'forbiddenRoutes': [
                x for x in p.get('forbiddenRoutes', []) if x != r
            ]
        }
    exact = {(r, i): v for v, (r, i) in requested.items() if i is not None}
    slots = []
    for r, cfg in routes.items():
        n = cfg['slots']
        peaks = [] if weekend else cfg.get('peakSlots', [])
        if type(n) is not int or n < 0 or any(type(i) is not int or not 1 <= i <= n for i in peaks):
            raise ValueError(f'Invalid slots: {r}')
        slots.extend((r, i, i in peaks) for i in range(1, n+1))
    vehicles = [v for v, info in fleet.items() if info.get('working') is True]
    reserve = len(vehicles) - len(slots)
    if reserve < 0:
        raise ValueError('Not enough working vehicles')
    hist = history(root, day, settings['historyDays'], overrides or {})
    prev = hist[0][1] if hist and hist[0] else {}
    def noise():
        return -math.log(-math.log(max(1e-12, min(1-1e-12, rng.random()))))
    base = np.full((len(vehicles), len(slots)), -np.inf)
    rest = []
    for j, v in enumerate(vehicles):
        p = prefs.get(v, {})
        probs = route_probs(list(dict.fromkeys(r for r, _, _ in slots)), p, weekend)
        # One random draw per route, not per slot; slot count does not multiply preference.
        route_scores = {r: math.log(max(w, 1e-9)) + noise() for r, w in probs.items()}
        want_peak = not weekend and rng.random() < p.get('peakPreference', 0)/100
        for k, (r, i, peak) in enumerate(slots):
            req = requested.get(v)
            if (req and (r != req[0] or (req[1] is not None and i != req[1]))) or exact.get((r, i), v) != v:
                continue
            if r not in probs:
                continue
            score = route_scores[r] + rng.random()*0.02
            if v in requested and requested[v][1] is None:
                # For explicit route-only orders, choose the driver's preferred type of graph.
                if not weekend:
                    score += 200 * (p.get('peakPreference', 0)/100 - 0.5) * (1 if peak else -1)
            elif want_peak and peak:
                score += 100
            if settings.get('preservePreviousSlot') and prev.get(v) == (r,i):
                score += 0.1
            base[j,k] = score
        streak = idle = 0
        for h in hist:
            if h is None or v not in h[0]: break
            streak += 1
        for h in hist:
            if h is None or v in h[0]: break
            idle += 1
        weight = max((x['weight'] for x in settings['restWeights'] if streak >= x['minConsecutiveWorkingDays']), default=1)
        known = [h for h in hist if h is not None]
        worked = sum(v in h[0] for h in known)
        fairness = (worked/len(known)-0.8)*3 if known else 0
        avoidance = p.get('weekendAvoidance', 0)/100 if weekend else 0
        rest.append(math.log(weight) - idle*1.5 + fairness + (math.log(1+20*avoidance/(1.01-avoidance))) + noise())
    cfg = settings['bkmReserve'][kind]
    nb = sum(v in BKM for v in vehicles)
    feasible = list(range(max(0,reserve-(len(vehicles)-nb)), min(nb,reserve)+1))
    target = cfg['preferred'] if rng.random()<0.8 else rng.randint(cfg['min'],cfg['max'])
    feasible.sort(key=lambda x: abs(x-target))
    for b in feasible:
        scores = np.full((len(vehicles),len(vehicles)), -np.inf)
        scores[:,:len(slots)] = base
        for j,v in enumerate(vehicles):
            if v in requested:
                continue
            start = len(slots) + (0 if v in BKM else b)
            end = len(slots) + (b if v in BKM else reserve)
            scores[j,start:end] = rest[j]
        try:
            rows, cols = linear_sum_assignment(scores, maximize=True)
        except ValueError:
            continue
        assigned = {c: vehicles[j] for j,c in zip(rows,cols) if c<len(slots)}
        output = {r: [] for r in routes}
        for k,(r,i,_) in enumerate(slots): output[r].append(assigned[k])
        validate(output, routes, fleet, prefs)
        for v,(r,i) in requested.items():
            if v not in output[r] or (i is not None and output[r][i-1] != v):
                raise ValueError(f'Approved request not assigned: {v}')
        return ''.join(f'{r}: {" ".join(vs)}\n' for r,vs in output.items() if vs)
    raise ValueError('No feasible assignment respecting forbidden routes')


def validate(output, routes, fleet, prefs):
    seen = set()
    for r,cfg in routes.items():
        if len(output[r]) != cfg['slots']: raise ValueError(f'Wrong slot count: {r}')
        for v in output[r]:
            if v in seen or fleet.get(v, {}).get('working') is not True or r in prefs.get(v, {}).get('forbiddenRoutes', []):
                raise ValueError(f'Invalid assignment: {r}/{v}')
            seen.add(v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--date', type=date.fromisoformat)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--scheduled', action='store_true')
    args = parser.parse_args()
    settings = load(args.root, 'generator/settings.json')
    now = datetime.now(ZoneInfo(settings['timezone']))
    if args.scheduled and now.strftime('%H') != settings['generationLocalTime'].split(':')[0]:
        print('Outside local generation hour'); return
    day = args.date or now.date()+timedelta(days=1)
    path = path_for(args.root, day)
    if path.exists() and not args.dry_run:
        print(f'Already exists: {path}'); return
    result = generate(args.root, day, random.Random(args.seed))
    print(result, end='')
    if not args.dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as f: f.write(result)


if __name__ == '__main__':
    main()
