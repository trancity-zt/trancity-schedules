"""Entry point for the Cloudflare-triggered, date-specific GitHub workflow."""
import argparse
import json
import random
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from generate import ROOT, generate, load, path_for, route_probs
from order_rules import apply_orders, parse_orders

KYIV = ZoneInfo('Europe/Kyiv')


def process(root, day, items, rng):
    path = path_for(root, day)
    fleet = load(root, 'vehicles.json')['vehicles']
    prefs = load(root, 'generator/preferences.json')
    weekend = day.weekday() >= 5
    routes = load(root, 'generator/routes.json')['weekend' if weekend else 'weekday']
    # Validate only accepted requests, never user submissions.
    requested = parse_orders(items, fleet, routes, prefs)
    if path.exists():
        # Read/write with newline translation disabled; retain existing line layout.
        with path.open(encoding='utf-8', newline='') as f:
            before = f.read()
        return apply_orders(before, requested, fleet, routes, prefs, weekend, rng, route_probs), before
    return generate(root, day, rng, orders=items), None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--date', default='')
    p.add_argument('--orders-json', default='[]')
    p.add_argument('--seed', type=int)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    today = datetime.now(KYIV).date()
    day = date.fromisoformat(a.date) if a.date else today + timedelta(days=1)
    if day <= today and not a.dry_run:
        raise SystemExit('Запізнілий запуск: наряд не змінено після початку дня (Europe/Kyiv)')
    items = json.loads(a.orders_json)
    result, before = process(a.root, day, items, random.Random(a.seed))
    print(result, end='')
    if a.dry_run or result == before:
        print('\nБез змін у файлах.')
        return
    if day <= datetime.now(KYIV).date():
        raise SystemExit('Дата вже настала. Наряд не змінено.')
    path = path_for(a.root, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x' if before is None else 'w', encoding='utf-8', newline='') as f:
        f.write(result)
    print(f'\n{"Створено" if before is None else "Оновлено"}: {path}')


if __name__ == '__main__':
    main()
