"""Approved orders only. No changes are written until the whole batch is feasible."""
import re
from dataclasses import dataclass

ROUTE = re.compile(r'^\d{1,3}[АБ]?$')
TOKEN = re.compile(r'#\d+[+-]?')


def canonical_vehicle(number, fleet):
    n = number.lstrip('#')
    if len(n) == 4 and n[0] in '12':
        n = str(int(n[1:]))
    v = '#' + n
    if v in fleet:
        return v
    v = '#' + str(int(n))
    if v in fleet:
        return v
    raise ValueError(f'Невідомий тролейбус: {number}')


def parse_orders(items, fleet, routes, prefs):
    if not isinstance(items, list) or not all(isinstance(s, str) for s in items):
        raise ValueError('orders must be a JSON array of strings')
    result = {}
    exact = {}
    for item in items:
        m = re.fullmatch(r'\s*(#?\d{1,4})\s*[-–—]\s*(\d{1,3}[AАaаBБbб]?)(?:\s*[/\-]\s*(\d{1,3})|\s+(\d{1,3}))?\s*', item)
        if not m:
            raise ValueError(f'Некоректне прийняте замовлення: {item}')
        v = canonical_vehicle(m[1], fleet)
        r = m[2].upper().replace('A', 'А').replace('B', 'Б')
        g = int(m[3] or m[4]) if m[3] or m[4] else None
        if fleet[v].get('working') is not True:
            raise ValueError(f'{v} не працює')
        if r not in routes or not routes[r]['slots']:
            raise ValueError(f'Немає маршруту {r} на цю дату')
        if g is not None and not 1 <= g <= routes[r]['slots']:
            raise ValueError(f'Немає графіка {r}/{g}')
        if v in result:
            old_r, old_g = result[v]
            if old_r != r or (old_g is not None and g is not None and old_g != g):
                raise ValueError(f'Конфлікт замовлень на {v}')
            g = g if g is not None else old_g
        result[v] = (r, g)
        if g is not None:
            if (r, g) in exact and exact[r, g] != v:
                raise ValueError(f'Конфлікт замовлень на {r}/{g}')
            exact[r, g] = v
    return result


@dataclass
class Slot:
    position: tuple
    active: str | None
    span: tuple
    marked: bool
    identifiers: tuple


def read_slots(text):
    """Preserve all original whitespace and explicit minus/plus replacements."""
    slots, seen = {}, set()
    offset = 0
    for line in text.splitlines(keepends=True):
        if not line.strip():
            offset += len(line)
            continue
        if ':' not in line:
            raise ValueError('Невідомий формат рядка наряду')
        left, right = line.split(':', 1)
        route = left.lstrip('\ufeff').strip().upper().replace('A', 'А').replace('B', 'Б')
        if not ROUTE.fullmatch(route) or any(r == route for r, _ in slots):
            raise ValueError(f'Некоректний або повторений маршрут: {route}')
        matches = list(TOKEN.finditer(right))
        if TOKEN.sub('', right).strip():
            raise ValueError(f'Некоректний запис графіка маршруту {route}')
        i, g = 0, 0
        while i < len(matches):
            m = matches[i]
            token = m.group()
            if token.endswith('+'):
                raise ValueError(f'Резерв без основної машини: {token}')
            g += 1
            marked = token.endswith('-')
            active = None if marked else token
            ids = [token.rstrip('-')]
            end = m.end()
            if marked and i + 1 < len(matches) and matches[i+1].group().endswith('+'):
                i += 1
                active = matches[i].group()[:-1]
                end = matches[i].end()
                ids.append(active)
            if set(ids) & seen or len(set(ids)) != len(ids):
                raise ValueError('У наявному наряді вже є дублікати')
            seen.update(ids)
            base = offset + len(left) + 1
            slots[route, g] = Slot((route, g), active, (base + m.start(), base + end), marked, tuple(ids))
            i += 1
        offset += len(line)
    return slots, seen


def apply_orders(text, requested, fleet, routes, prefs, weekend, rng, route_probs):
    if not requested:
        return text
    slots, _ = read_slots(text)
    marked_ids = {v for slot in slots.values() if slot.marked for v in slot.identifiers}
    original = {pos: slot.active for pos, slot in slots.items()}
    active = dict(original)
    protected = set()
    exact = {(r, g): v for v, (r, g) in requested.items() if g is not None}
    def matches(pos, spec):
        r, g = spec
        return pos is not None and pos[0] == r and (g is None or pos[1] == g)
    def allows(v, pos):
        return (
            v in fleet
            and fleet[v].get('working') is True
            and (
                pos[0] not in prefs.get(v, {}).get('forbiddenRoutes', [])
                or (v in requested and matches(pos, requested[v]))
            )
        )
    def peak(pos):
        return not weekend and pos[1] in routes.get(pos[0], {}).get('peakSlots', [])
    def ppeak(v):
        return 0 if weekend else prefs.get(v, {}).get('peakPreference', 0)/100
    def affinity(v, r):
        return route_probs(list(dict.fromkeys(p[0] for p in slots)), prefs.get(v, {}), weekend).get(r, 0)
    # Exact requests first. Preserve requests that already match, unless another exact request needs that slot.
    for v, spec in requested.items():
        src = next((p for p, val in active.items() if val == v), None)
        if matches(src, spec) and exact.get(src, v) == v:
            protected.add(src)
    ordered = sorted(requested.items(), key=lambda item: (item[1][1] is None, -ppeak(item[0])))
    for v, spec in ordered:
        src = next((p for p, val in active.items() if val == v), None)
        if matches(src, spec) and exact.get(src, v) == v:
            protected.add(src)
            continue
        if (src is not None and slots[src].marked) or (src is None and v in marked_ids):
            raise ValueError(f'{v} має ручну позначку -/+; потрібна ручна зміна')
        candidates = []
        for pos, slot in slots.items():
            other = active[pos]
            if not matches(pos, spec) or slot.marked or pos in protected or exact.get(pos, v) != v:
                continue
            if other is None or not allows(v, pos):
                continue
            if src is not None and not allows(other, src):
                continue
            # A preferred peak slot outranks route preferences of the displaced vehicle.
            # A non-peak bus on a peak slot is a better candidate than a peak-preferring bus.
            peak_fit = (1 if peak(pos) else -1) * (2*ppeak(v)-1)
            displaced_peak = ppeak(other) * ((int(peak(src)) if src is not None else 0) - int(peak(pos))) if not weekend else 0
            before = affinity(other, pos[0])
            after = affinity(other, src[0]) if src is not None else 0
            score = 100*peak_fit + 30*displaced_peak + 4*(after-before) + rng.random()*0.001
            if peak(pos):
                score -= 10*ppeak(other)
            # Prefer an uncommitted vehicle, all else being equal.
            if other in requested and not matches(src, requested[other]):
                score -= 2
            candidates.append((score, pos))
        if not candidates:
            raise ValueError(f'Не знайдено допустимої заміни для {v}: {spec[0]}/{spec[1] or "будь-який"}')
        _, pos = max(candidates)
        other = active[pos]
        active[pos] = v
        if src is not None:
            active[src] = other
        protected.add(pos)
        print(f'{v}: {src or "резерв"} -> {pos}; {other}: {pos} -> {src or "резерв"}')
    for v, spec in requested.items():
        if not any(val == v and matches(pos, spec) for pos, val in active.items()):
            raise ValueError(f'Конфлікт прийнятих замовлень: {v}')
    occupied = [v for v in active.values() if v is not None]
    if len(occupied) != len(set(occupied)):
        raise ValueError('Дублікати після заміни')
    edits = [(slots[p].span, v) for p, v in active.items() if v != original[p]]
    for (start, end), v in sorted(edits, reverse=True):
        text = text[:start] + v + text[end:]
    return text
