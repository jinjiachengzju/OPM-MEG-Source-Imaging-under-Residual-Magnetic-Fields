from pathlib import Path
import csv
import numpy as np
import pandas as pd

# Files should be placed in the same folder as this script.
COMSOL_CSV = Path("sensor_B_global_comsol_rowwise.csv")
GEOMETRY_CSV = Path("sensor_geometry_M128_zhead0p55.csv")
OUTPUT_CSV = Path("sensor_B_local_M128_theta5deg.csv")

EXPECTED_SENSORS = 128
EXPECTED_COLUMNS = 7
COORDINATE_TOLERANCE_M = 1e-8


def read_comsol_rowwise_csv(path: Path) -> pd.DataFrame:
    """Read COMSOL row-wise export while ignoring metadata/header lines starting with %."""
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            first = row[0].strip()
            if not first or first.startswith("%"):
                continue
            rows.append(row)

    if len(rows) != EXPECTED_SENSORS:
        raise ValueError(
            f"Expected {EXPECTED_SENSORS} numeric sensor rows, found {len(rows)}. "
            "Export only theta_ax=5 deg and the 128-point Cut Point 3D dataset."
        )

    if any(len(row) != EXPECTED_COLUMNS for row in rows):
        widths = sorted({len(row) for row in rows})
        raise ValueError(
            f"Expected exactly {EXPECTED_COLUMNS} columns "
            "(x,y,z,Bx,By,Bz,Bnorm); found row widths {widths}."
        )

    data = np.asarray(rows, dtype=np.float64)
    return pd.DataFrame(
        data,
        columns=[
            "x_m",
            "y_m",
            "z_m",
            "Bx_global_nT",
            "By_global_nT",
            "Bz_global_nT",
            "Bnorm_comsol_nT",
        ],
    )


def main() -> None:
    field = read_comsol_rowwise_csv(COMSOL_CSV)
    geom = pd.read_csv(GEOMETRY_CSV)

    if len(geom) != EXPECTED_SENSORS:
        raise ValueError(
            f"Expected {EXPECTED_SENSORS} rows in {GEOMETRY_CSV}, found {len(geom)}."
        )

    # Match by coordinates rather than assuming COMSOL preserved row order.
    target = geom[["x_comsol_m", "y_comsol_m", "z_comsol_m"]].to_numpy()
    observed = field[["x_m", "y_m", "z_m"]].to_numpy()
    d2 = np.sum((target[:, None, :] - observed[None, :, :]) ** 2, axis=2)
    match = np.argmin(d2, axis=1)
    match_error = np.sqrt(d2[np.arange(EXPECTED_SENSORS), match])

    if len(np.unique(match)) != EXPECTED_SENSORS:
        raise ValueError("Coordinate matching is not one-to-one.")
    if match_error.max() > COORDINATE_TOLERANCE_M:
        raise ValueError(
            f"Maximum coordinate mismatch is {match_error.max():.3e} m. "
            "Check R_SENSORS=0.11 m, zhead=0.55 m, units, and axis orientation."
        )

    field = field.iloc[match].reset_index(drop=True)
    B_global = field[
        ["Bx_global_nT", "By_global_nT", "Bz_global_nT"]
    ].to_numpy()

    ux = geom[["local_x_X", "local_x_Y", "local_x_Z"]].to_numpy()
    uy = geom[["local_y_X", "local_y_Y", "local_y_Z"]].to_numpy()
    uz = geom[["local_z_X", "local_z_Y", "local_z_Z"]].to_numpy()

    result = geom.copy()
    result.insert(1, "theta_ax_deg", 5.0)
    result["Bx_global_nT"] = B_global[:, 0]
    result["By_global_nT"] = B_global[:, 1]
    result["Bz_global_nT"] = B_global[:, 2]
    result["Bnorm_nT"] = np.linalg.norm(B_global, axis=1)
    result["Bnorm_comsol_nT"] = field["Bnorm_comsol_nT"].to_numpy()

    result["Bx_local_nT"] = np.einsum("ij,ij->i", B_global, ux)
    result["By_local_nT"] = np.einsum("ij,ij->i", B_global, uy)
    result["Bz_local_nT"] = np.einsum("ij,ij->i", B_global, uz)
    result["Bnorm_local_check_nT"] = np.sqrt(
        result["Bx_local_nT"] ** 2
        + result["By_local_nT"] ** 2
        + result["Bz_local_nT"] ** 2
    )

    comsol_norm_error = np.max(
        np.abs(result["Bnorm_nT"] - result["Bnorm_comsol_nT"])
    )
    local_norm_error = np.max(
        np.abs(result["Bnorm_nT"] - result["Bnorm_local_check_nT"])
    )

    result.to_csv(OUTPUT_CSV, index=False, float_format="%.12e")

    print(f"Saved: {OUTPUT_CSV}")
    print("\nSensor field magnitude statistics (nT):")
    print(result["Bnorm_nT"].describe()[["min", "mean", "std", "max"]])
    print(f"\nMaximum coordinate matching error: {match_error.max():.3e} m")
    print(f"Maximum COMSOL norm check error: {comsol_norm_error:.3e} nT")
    print(f"Maximum global/local norm check error: {local_norm_error:.3e} nT")


if __name__ == "__main__":
    main()
