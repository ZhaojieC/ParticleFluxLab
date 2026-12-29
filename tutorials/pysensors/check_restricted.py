"""Independent Decimal check with manually enumerated access sets."""
import csv
from decimal import Decimal as D
from hashlib import sha256
from restricted import TABLE, restrict

assert __debug__
assert sha256(TABLE.read_bytes()).hexdigest() == "021a6e4089e43ca41815cbc2bda4140a8ddf85f3c3295efae3835fb0778c1d26"
with TABLE.open() as f:
    rows = {r["layout"]: r for r in csv.DictReader(f)}
answer = restrict()
assert len(answer) == 6
for block, allowed in {"2":"1-3 1-4 1-5 3-4 3-5 4-5",
                       "3":"1-2 1-4 1-5 2-4 2-5 4-5",
                       "23":"1-4 1-5 4-5"}.items():
    labels = allowed.split()
    for objective in ("field","flux"):
        chosen = [r for r in answer if r[0] == block and r[2] == objective]
        key = "dev_"+objective
        winners = [s for s in labels if all(D(rows[s][key]) <= D(rows[t][key])+D("1e-10") for t in labels)]
        assert winners == [r[3] for r in chosen] == (["3-4"] if (block,objective)==("2","flux") else ["1-5"])
        assert chosen[0][4] and chosen[0][1] == len(labels)
        assert chosen[0][5:] == [rows[winners[0]][k] for k in ("dev_field","dev_flux","test_field","test_flux")]
print("PASS locked table, 6/6/3 eligible pairs, six unique optima and all reported errors")
