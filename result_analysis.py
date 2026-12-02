import re
import numpy as np
import json
import pandas as pd
from pathlib import Path

METHODS = [
    "TBE/AVTZ",
    "CIS(D)",
    "CC2",
    "ADC(2)",
    "CCSD",
    "ADC(3)",
]

def extract_energies(text, label):
    pattern = re.escape(label) + r":\s*\[([^\]]+)\]"
    matches = re.findall(pattern, text, re.DOTALL)

    if not matches:
        return np.array([])

    return np.fromstring(matches[-1], sep=" ")

def load_quest(label, molecule=None):

    filename = f"questdata/{label}.json"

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
        if "[F]" in symmetry:
            continue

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

        row["RPA"] = np.nan
        row["CC-BSE"] = np.nan

        rows.append(row)

    columns = [
        "Molecule", "State", "State index",
        "Spin", "Type", "V/R",
        "RPA", "CIS(D)", "CC2", "ADC(2)",
        "CC-BSE", "CCSD", "ADC(3)", "TBE/AVTZ"
    ]

    return pd.DataFrame(rows, columns=columns)


def add_calculated_energies(df, label):

    # Read molecule results file
    text = Path(f"results/{label}.txt").read_text()

    # Extract CC-BSE energies
    bse_sing = extract_energies(
        text, "Singlet excitation energies (eV)"
    )

    bse_trip = extract_energies(
        text, "Triplet excitation energies (eV)"
    )

    # Extract RPA energies
    rpa_sing = extract_energies(
        text, "Singlet energies (eV)"
    )

    rpa_trip = extract_energies(
        text, "Triplet energies (eV)"
    )

    # Assign energies separately for singlets and triplets
    for spin, rpa, bse in [
        (1, rpa_sing, bse_sing),
        (3, rpa_trip, bse_trip)
    ]:

        indices = df.index[df["Spin"] == spin]

        for i, idx in enumerate(indices):

            if i < len(rpa):
                df.loc[idx, "RPA"] = rpa[i]

            if i < len(bse):
                df.loc[idx, "CC-BSE"] = bse[i]

    return df

labels = sorted((p.stem for p in Path("questdata").glob("*.json")),key=str.casefold)

with open("results/data_comp.csv","w") as file:
    for label in labels:

        df = load_quest(label)
        df = add_calculated_energies(df, label)

        file.write(f"{label}\n")
        df.to_csv(file,index=False,float_format="%.3f")
        file.write("\n\n")
