"""
groups.py - proper dialogue keys for group-wise splitting.
en rows carry their dialogue id in the row id (en__<dialogue>__user_turn_<n>). The other five languages use flat
integer ids; the dataset-semantics audit showed consecutive ids are consecutive turns of ONE call (a new call starts
where the assistant message is NULL or the id sequence jumps) and wrote the reconstruction to
agents/dataset-semantics/flat_dialogue_keys.csv. Without this, those 2000 rows would each be their own group and
turns of the same call (same speaker, same booking) could sit on both sides of a split.
"""
import csv

from common import LAB

_FLAT = f"{LAB}/agents/dataset-semantics/flat_dialogue_keys.csv"


def dialogue_keys(items):
    flat = {}
    with open(_FLAT) as f:
        for r in csv.DictReader(f):
            flat[r["id"]] = f"{r['language']}:{int(r['dialogue'])}"
    keys = []
    for it in items:
        parts = it["conv"].split("__")
        if len(parts) >= 3:
            keys.append(f"{it['lang']}:{parts[1]}")
        else:
            keys.append(flat[it["conv"]])
    return keys
