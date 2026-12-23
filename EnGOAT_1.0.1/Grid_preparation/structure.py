"""
Reading a CIF file into a periodic structure (from CIF_converter.py / cif_to_eqeq.py).

Any CIF is read with gemmi: esd notation like 11.9190(0), multi-block files, and symmetry given either as
an explicit operator loop or only as a space-group name/number. The structure is expanded to all atoms
of the unit cell (P1). Substitutional / mixed-occupancy disorder (several atoms within 0.3 A after
the expansion) is resolved by keeping the atom with the highest occupancy.

Cartesian convention (same as ase / the cube files): a along x, b in the xy plane.
"""
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Structure:
    name: str
    elements: list                      #element symbols, in file order
    type_symbols: list                  #as written in the CIF (may carry an oxidation state, e.g. "Fe3+")
    frac: np.ndarray                    #(N, 3) fractional coordinates in [0, 1)
    cellpar: tuple                      #a, b, c (A), alpha, beta, gamma (degrees)
    cell: np.ndarray                    #(3, 3) lattice vectors (rows), A
    log: list = field(default_factory=list)   #notes for the user (disorder, data block, ...)

    @property
    def positions(self):
        """Cartesian coordinates (A)"""
        return self.frac @ self.cell

    def formula(self):
        counts = {}
        for element in self.elements:
            counts[element] = counts.get(element, 0) + 1
        return " ".join(f"{e}{n if n > 1 else ''}" for e, n in counts.items())

    def EnGOAT_atoms(self):
        """Atoms in the format of EnGOAT_data["atoms"] (IDs Si1, Si2, O1, ... in file order, as when the
        cube file written from this structure is read by the engine)"""
        from ase.data import atomic_numbers
        atoms, counts = {}, {}
        for element, center in zip(self.elements, self.positions):
            counts[element] = counts.get(element, 0) + 1
            atoms[f"{element}{counts[element]}"] = {"Z": int(atomic_numbers[element]), "type": element,
                                                     "center": [float(x) for x in center]}
        return atoms

    def without(self, elements):
        """Copy without the atoms of the given elements (e.g. the probe ions of the CIF)"""
        keep = [i for i, e in enumerate(self.elements) if e not in set(elements)]
        return Structure(name=self.name, elements=[self.elements[i] for i in keep],
                         type_symbols=[self.type_symbols[i] for i in keep], frac=self.frac[keep],
                         cellpar=self.cellpar, cell=self.cell, log=list(self.log))

    def write_p1_cif(self, path, decimals=6):
        """Minimal, fully expanded P1 CIF (every atom of the unit cell explicitly)"""
        a, b, c, alpha, beta, gamma = self.cellpar
        lines = [f"data_{self.name}",
                 f"_cell_length_a    {a:.{decimals}f}", f"_cell_length_b    {b:.{decimals}f}",
                 f"_cell_length_c    {c:.{decimals}f}", f"_cell_angle_alpha {alpha:.{decimals}f}",
                 f"_cell_angle_beta  {beta:.{decimals}f}", f"_cell_angle_gamma {gamma:.{decimals}f}",
                 "_symmetry_space_group_name_H-M 'P 1'",
                 "loop_", "_atom_site_label", "_atom_site_type_symbol",
                 "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z"]
        counts = {}
        for element, type_symbol, (x, y, z) in zip(self.elements, self.type_symbols, self.frac):
            counts[element] = counts.get(element, 0) + 1
            lines.append(f"{element + str(counts[element]):<8s}{type_symbol:<6s}"
                         f"{x:>{decimals + 4}.{decimals}f}{y:>{decimals + 4}.{decimals}f}{z:>{decimals + 4}.{decimals}f}")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def cellpar_to_cell(cellpar):
    """Lattice vectors (rows) from a, b, c, alpha, beta, gamma: a along x, b in the xy plane (ase convention)"""
    a, b, c, alpha, beta, gamma = cellpar
    ca, cb, cg = (math.cos(math.radians(x)) for x in (alpha, beta, gamma))
    sg = math.sin(math.radians(gamma))
    if abs(cg) < 1e-12:                                     #exact 90 degrees without rounding noise
        cg = 0.0
    if abs(ca) < 1e-12:
        ca = 0.0
    if abs(cb) < 1e-12:
        cb = 0.0
    cx = cb
    cy = (ca - cb * cg) / sg
    cz = math.sqrt(max(0.0, 1.0 - cx * cx - cy * cy))
    return np.array([[a, 0.0, 0.0], [b * cg, b * sg, 0.0], [c * cx, c * cy, c * cz]])


def _select_block(doc, block_name=None, log=None):
    """The named block, the only block, or the first block that contains atom sites"""
    if block_name is not None:
        block = doc.find_block(block_name)
        if block is None:
            raise ValueError(f"No block named {block_name!r} in the CIF. Blocks: {[b.name for b in doc]}")
        return block
    if len(doc) == 1:
        return doc.sole_block()
    for block in doc:
        if block.find_loop("_atom_site_fract_x") or block.find_loop("_atom_site_label"):
            if log is not None:
                log.append(f"Multi-block CIF: using block {block.name!r}.")
            return block
    if log is not None:
        log.append(f"Multi-block CIF without atom sites in any block: using the first block {doc[0].name!r}.")
    return doc[0]


def _resolve_disorder(elements, type_symbols, frac, occupancies, cell, tolerance, log):
    """Atoms within `tolerance` (A, minimum image) of each other are one disordered site:
    keep the atom with the highest occupancy. Vectorized with a periodic neighbour search."""
    from scipy.spatial import cKDTree

    n = len(elements)
    if n < 2:
        return list(range(n))

    positions = (frac % 1.0) @ cell
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    images = (positions[None, :, :] + (shifts @ cell)[:, None, :]).reshape(-1, 3)
    image_owner = np.tile(np.arange(n), len(shifts))
    tree = cKDTree(images)

    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, neighbours in enumerate(tree.query_ball_point(positions, tolerance)):
        for j in image_owner[neighbours]:
            if j != i:
                parent[find(i)] = find(j)

    clusters = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)

    keep = []
    for members in clusters.values():
        best = max(members, key=lambda i: occupancies[i])
        keep.append(best)
        if len(members) > 1:
            description = ", ".join(f"{type_symbols[i]} (occ={occupancies[i]:.2f})" for i in members)
            log.append(f"Disordered site: {description} -> kept {type_symbols[best]}")
    return sorted(keep)


def read_cif(cif_file, block_name=None, resolve_disorder=True, disorder_tolerance=0.3):
    """Read any CIF and return the full unit cell (P1) as a Structure"""
    import gemmi

    cif_file = str(cif_file)
    log = []
    doc = gemmi.cif.read(cif_file)
    block = _select_block(doc, block_name, log)
    small = gemmi.make_small_structure_from_block(block)
    if small.cell.a == 0:
        raise ValueError(f"No unit cell parameters found in {cif_file!r}.")

    sites = small.get_all_unit_cell_sites()             #all symmetry operators applied, duplicates merged
    if not sites:
        raise ValueError(f"No atom sites found in {cif_file!r}.")

    cellpar = (small.cell.a, small.cell.b, small.cell.c, small.cell.alpha, small.cell.beta, small.cell.gamma)
    cell = cellpar_to_cell(cellpar)

    elements = [site.element.name for site in sites]
    type_symbols = [(site.type_symbol.strip() if site.type_symbol else "") or site.element.name for site in sites]
    frac = np.array([[site.fract.x, site.fract.y, site.fract.z] for site in sites], dtype=float) % 1.0
    occupancies = [float(site.occ) for site in sites]

    unknown = sorted({e for e in elements if e in ("X", "")})
    if unknown:
        raise ValueError(f"Atom sites with unknown elements in {cif_file!r}.")

    n_expanded = len(elements)
    if resolve_disorder:
        keep = _resolve_disorder(elements, type_symbols, frac, occupancies, cell, disorder_tolerance, log)
        elements = [elements[i] for i in keep]
        type_symbols = [type_symbols[i] for i in keep]
        frac = frac[keep]

    log.insert(0, f"{len(small.sites)} asymmetric-unit site(s) expanded to {n_expanded} atom(s)"
                  + (f", {len(elements)} after resolving disorder." if len(elements) != n_expanded else "."))

    name = small.name or Path(cif_file).stem
    return Structure(name=name, elements=elements, type_symbols=type_symbols, frac=frac,
                     cellpar=cellpar, cell=cell, log=log)
