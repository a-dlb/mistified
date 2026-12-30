# -*- coding: utf-8 -*-
"""
Created on Wed Dec 30 13:45:51 2026

@author: antoi
"""

"""
View factors between the driver and the cabin surfaces.
MA.THER I, report 3, June 1993, pp. 5-6.
"""

from pathlib import Path
import numpy as np


def relative_areas(F):
    """
    Recover the relative areas from the reciprocity relation.
    """
    n = len(F)
    equations = []

    # For each pair of surfaces, A_i F_ij - A_j F_ji = 0
    for i in range(n):
        for j in range(i+1, n):
            row = np.zeros(n)
            row[i] = F[i, j]
            row[j] = -F[j, i]
            equations.append(row)

    # Only the ratios matter, so we can take the roof area equal to 1.
    # Least squares since the values in the table are rounded.
    M = np.array(equations)
    areas = np.ones(n)
    areas[1:] = np.linalg.lstsq(M[:, 1:], -M[:, 0], rcond=None)[0]
    return areas


def driver_view_factors(F):
    """
    Group the 7 body parts into a single node.
    """
    areas = relative_areas(F)
    factors = np.zeros(20)

    # Each of the last 7 rows gives the view from one body part.
    for i in range(20, 27):
        # Only the first 20 columns refer to the cabin, so we leave out
        # exchanges between body parts and weight each row by its area.
        factors += areas[i] * F[i, :20]
    
    # Normalize the 20 area-weighted sums to get the weights for T_mrt.
    factors /= sum(factors)

    # Same numbering as in MA.THER (1 to 20)
    return dict(enumerate(factors, start=1))


def main(verbose=True):
    path = Path(__file__).with_name("MATHER_27x27.csv")
    lines = path.read_text().replace(",", ".").splitlines()
    F = np.loadtxt(lines, delimiter=";")

    f = driver_view_factors(F)

    # MA.THER groups the rear window and both rear side windows together.
    # Marcos et al. give the total side glazing area on each side.
    # Assume the front and rear side windows have the same area.
    A_rw = 0.29 * 1.00
    A_side = 1.45 * 0.29
    A_side_rear = A_side/2
    A_rear = A_rw + 2*A_side_rear

    F_rw = f[7] * A_rw / A_rear
    F_side_rear = f[7] * A_side_rear / A_rear

    F_ws = f[3] + f[4] + f[5]
    F_lsw = f[8] + f[9] + f[10] + f[11] + F_side_rear
    F_rsw = f[6] + F_side_rear

    # Same temperature for the roof and the sunroof
    F_roof = f[1] + f[2]
    F_floor = f[16]

    # No distinction between left and right doors in MA.THER
    F_front_door = (f[17] + f[18])/2
    F_rear_door = f[19]/2

    # Seat, dashboard, centre console and windshield pillars
    F_h_m = f[12] + f[13] + f[14] + f[15] + f[20]

    # Same order as in Model2
    F_h_glaz = [F_ws, F_rw, F_lsw, F_rsw]
    F_h_bod = [F_roof, F_front_door, F_rear_door,
               F_front_door, F_rear_door, F_floor]

    F_total = sum(F_h_glaz) + sum(F_h_bod) + F_h_m

    if verbose:
        for i, value in enumerate(F_h_glaz, start=1):
            print(f"F_h_glaz[{i}]={value:.8f}".replace(".", ","))
        for i, value in enumerate(F_h_bod, start=1):
            print(f"F_h_bod[{i}]={value:.8f}".replace(".", ","))
        print(f"F_h_m={F_h_m:.8f}".replace(".", ","))

        print(f"\nSum of the view factors = {F_total:.3f}")

    return F_h_glaz, F_h_bod, F_h_m


if __name__ == "__main__":
    main()


