
import json
import pandas as pd

METHODS = [
    "TBE/AVTZ",
    "CIS(D)",
    "CC2",
    "ADC(2)",
    "CCSD",
    "ADC(3)",
]

def load_quest(filename, molecule=None):
    with open(filename, "r") as f:
        data = json.load(f)

    rows = []
    state_counts = {}

    for entry in data:
        name = entry["Molecule"].strip()

        if molecule is not None:
            if name.casefold() != molecule.strip().casefold():
                continue

        spin = int(entry["Spin"])
        symmetry = entry["State"].strip()

        # Count occurrences of each symmetry within
        # each molecule and spin multiplicity.
        key = (name, spin, symmetry)
        state_counts[key] = state_counts.get(key, 0) + 1

        row = {
            "Molecule": name,
            "State": symmetry,
            "State index": state_counts[key],
            "Spin": spin,
            "Type": entry.get("Type"),
            "V/R": entry.get("V/R"),
        }

        for method in METHODS:
            row[method] = entry.get(method)

        row["RPA"] = None
        row["CC-BSE"] = None

        rows.append(row)

    columns = [
        "Molecule", "State", "State index",
        "Spin", "Type", "V/R",
        "RPA", "CIS(D)", "CC2", "ADC(2)",
        "CC-BSE", "CCSD", "ADC(3)", "TBE/AVTZ"
    ]

    return pd.DataFrame(rows, columns=columns)


df = load_quest("questdata/HSiF.json")

print(df.to_string(index=False))
# df.to_csv("ammonia_extracted.csv", index=False)
