"""Post hoc access exercise. Only an existing two-sensor score table is read."""
import csv
import hashlib
from itertools import combinations
from pathlib import Path

TABLE = Path(__file__).parent / "data/two/scores.csv"
TOL = 1e-10


def restrict():
    with TABLE.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    expected = [f"{a}-{b}" for a, b in combinations(range(1, 6), 2)]
    assert [r["layout"] for r in rows] == expected
    assert all(int(r["rank"]) == 2 for r in rows)
    result = []
    for blocked in ("2", "3", "23"):
        pool = [r for r in rows if set(blocked).isdisjoint(r["layout"])]
        assert len(pool) == (3 if blocked == "23" else 6)
        for objective in ("field", "flux"):
            # Freeze all development ties in lexicographic order before reporting tests.
            col = "dev_" + objective
            low = min(float(r[col]) for r in pool)
            tied = [r for r in pool if float(r[col])-low <= TOL]
            for j, r in enumerate(tied):
                result.append([blocked, len(pool), objective, r["layout"], j == 0,
                               *(r[k] for k in ("dev_field","dev_flux","test_field","test_flux"))])
    return result


if __name__ == "__main__":
    print("Post hoc. Blocked 23 means both. SHA256",hashlib.sha256(TABLE.read_bytes()).hexdigest())
    print("Blocked N Objective Layout First Dev_field Dev_flux Test_field Test_flux")
    for item in restrict():
        print(*item[:5], *(f"{float(v):.9f}" for v in item[5:]))
