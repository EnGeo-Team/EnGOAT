import numpy as np


def get_process_cross_vector(start_point, end_point, C1_C2_TS, Cluster_ID, shape, TS_ID=None, blocked=()):
    """
    Find the periodic-boundary cross vector of the process C1 --TS--> C2.

    Breadth-first search from start_point (center of C1) to end_point (center of C2) through
    points labelled C1 or C2.

    Parameters
    ----------
    start_point, end_point : (i, j, k)
    C1_C2_TS : (C1, C2, TS) cluster IDs and transition state ID
    Cluster_ID : flat list (or 1D array) of cluster IDs, index p = (i*Nb + j)*Nc + k
    shape : (Na, Nb, Nc)
    TS_ID : flat list of transition state IDs. If given, a step between a C1 point and a
            C2 point is only allowed through the transition state being evaluated (otherwise
            the search can reach C2 through points of other transition states, which are still
            labelled C1/C2, and return the wrong crossing).
    blocked : flat indices that may not be visited (other transition states between C1 and C2)

    Returns
    -------
    np.ndarray [cross_a, cross_b, cross_c], or None if the endpoint cannot be reached.
    """
    Na, Nb, Nc = shape
    NbNc = Nb * Nc
    C1, C2, TS = (int(x) for x in C1_C2_TS)
    single_basin = C1 == C2

    start = (int(start_point[0]) * Nb + int(start_point[1])) * Nc + int(start_point[2])
    end = (int(end_point[0]) * Nb + int(end_point[1])) * Nc + int(end_point[2])

    def ID_of(q):
        return 0 if q in blocked else Cluster_ID[q]

    checked = {start}
    point_list = [(start, 0, 0, 0)]
    point_index = 0

    while point_index < len(point_list):
        p, ci, cj, ck = point_list[point_index]
        i, rest = divmod(p, NbNc)
        j, k = divmod(rest, Nc)

        neighbours = (
            (p - i * NbNc + ((i + 1) % Na) * NbNc, ci + (1 if i == Na - 1 else 0), cj, ck),
            (p - i * NbNc + ((i - 1) % Na) * NbNc, ci + (-1 if i == 0 else 0), cj, ck),
            (p - j * Nc + ((j + 1) % Nb) * Nc, ci, cj + (1 if j == Nb - 1 else 0), ck),
            (p - j * Nc + ((j - 1) % Nb) * Nc, ci, cj + (-1 if j == 0 else 0), ck),
            (p - k + (k + 1) % Nc, ci, cj, ck + (1 if k == Nc - 1 else 0)),
            (p - k + (k - 1) % Nc, ci, cj, ck + (-1 if k == 0 else 0)),
        )

        for n, n_ci, n_cj, n_ck in neighbours:
            neighbour_id = ID_of(n)
            if neighbour_id != C1 and neighbour_id != C2:               #Only C1 and C2 are included
                continue

            if (TS_ID is not None and not single_basin and neighbour_id != ID_of(p)
                    and TS_ID[p] != TS and TS_ID[n] != TS):            #C1 <-> C2 only through the evaluated TS
                continue

            if n in checked:
                continue
            checked.add(n)
            point_list.append((n, n_ci, n_cj, n_ck))

            if n == end:                                                #Endpoint reached
                return np.array([n_ci, n_cj, n_ck], dtype=np.int64)

        point_index += 1

    return None                                                         #Endpoint not found
