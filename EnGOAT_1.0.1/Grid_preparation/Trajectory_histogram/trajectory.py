"""
MD trajectory (.xyz, NVT) + CIF -> free energy grid of the mobile atoms -> cube file for EnGOAT.

    structure  = read_cif(CIF_file)                     unit cell, framework atoms, symmetry (Grid_preparation/structure.py)
    supercell  = repetitions of the CIF cell in the MD box: from Lattice="..." (extended XYZ), otherwise from the
                 number and the extent of the framework atoms of the first frame
    shift      = translation between the MD box and the CIF cell: the time-averaged framework, folded into the unit
                 cell, is matched to the CIF atoms (RMSD in the log; a poor match is only a warning)
    optional   "supercell" (repetitions) and "origin" (A: the point of the MD coordinates at the origin of the CIF
                 cell) replace the detection and the match, e.g. for a trajectory of the mobile atoms only
    histogram  = positions of the mobile atoms (e.g. all Li) of every used frame, folded into the unit cell and
                 counted on the grid (grid point (i,j,k) at (i/Na, j/Nb, k/Nc), nearest grid point)
    symmetry   = the counts are averaged over the symmetry orbits of the grid (CIF space group, without the mobile atoms)
    energies   = F = -RT ln(P / P_max) in kJ/mol; points never visited are walls (WALL above the minimum)
    diffusion  = optional (time between frames given): MSD of the unwrapped mobile atoms (multi-origin, FFT),
                 D along a, b, c, x, y, z and isotropic, in blocks -> MD_diffusion.json (Diffusion > MD diffusion)

Output folder: <cube>, <stem>_P1.cif, <stem>_trajectory.npz, trajectory.json, MD_diffusion.json
The log is the TRAJECTORY section of the EnGOAT log (output.log), see FES_analysis.run(..., sampling=...) with a
"trajectory_file" in the sampling parameters (Grid_preparation/Grid_sampling/pipeline.py, run_sampling).

The .xyz file: one frame = number of atoms, comment line, one line per atom "element x y z ..." (A). The atoms must be
in the same order in every frame. An extended XYZ comment line may give the cell (Lattice="ax ay az bx by bz cx cy cz")
and the columns (Properties=species:S:1:pos:R:3:...).
"""
import json
import logging
import os
import re
import time
from pathlib import Path

import numpy as np

from FES_analysis.logformat import LINE, header, kv, xyz, done
from Grid_preparation import grid as grid_tools

logger = logging.getLogger("EnGOAT.sampling")         #part of the EnGOAT log, like the grid sampling

R_KJ = 8.314462618e-3                                 #kJ/(mol K)
WALL = grid_tools.WALL_ENERGY                         #kJ/mol above the minimum: never visited
DEFAULT_SPACING = 0.2                                 #A
FRAMEWORK_EVERY = 10                                  #the framework is averaged over every 10th used frame
MATCH_WARNING = 0.5                                   #A: RMSD of the framework match above which the log warns
MSD_MAX_FRAMES = 20000                                #frames used for the MSD (evenly strided if there are more)
MSD_BLOCKS = 4                                        #blocks of the trajectory for D and its standard deviation
FIT_WINDOW = (0.1, 0.4)                               #part of the block length over which the MSD is fitted
A2_PER_PS_TO_CM2_PER_S = 1e-4


# ----------------------------------------------------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------------------------------------------------

def parse_comment(comment):
    """Cell (rows a, b, c in A, or None) and the columns of the species and the positions of an (extended) XYZ
    comment line"""
    cell = None
    match = re.search(r'Lattice\s*=\s*"([^"]+)"', comment)
    if match:
        values = [float(x) for x in match.group(1).split()]
        if len(values) == 9:
            cell = np.array(values).reshape(3, 3)
    species, position = 0, 1
    match = re.search(r'Properties\s*=\s*(\S+)', comment)
    if match:
        parts = match.group(1).split(":")
        column = 0
        for name, kind, count in zip(parts[0::3], parts[1::3], parts[2::3]):
            if name.lower() == "species":
                species = column
            elif name.lower() == "pos":
                position = column
            column += int(count)
    return cell, species, position


class XYZReader:
    """Frames of an .xyz file, one at a time (the file is never read as a whole)"""

    def __init__(self, path):
        self.path = str(path)
        self.size = os.path.getsize(self.path)
        with open(self.path, "r", encoding="utf-8", errors="replace") as f:
            self.n_atoms = int(f.readline().split()[0])
            self.comment = f.readline().rstrip("\n")
            self.cell, self.species_column, self.position_column = parse_comment(self.comment)
            lines = [f.readline() for _ in range(self.n_atoms)]
            self.frame_bytes = sum(len(line) for line in lines) + len(self.comment) + 2 + len(str(self.n_atoms))
        if len(lines) < self.n_atoms or not lines[-1].strip():
            raise ValueError(f"{os.path.basename(self.path)}: the first frame is incomplete")
        self.elements = [element_symbol(line.split()[self.species_column]) for line in lines]
        self.first = self.positions(lines)

    def positions(self, lines):
        """(n, 3) positions of atom lines"""
        p = self.position_column
        return np.array([line.split()[p:p + 3] for line in lines], dtype=float)

    def estimated_frames(self):
        return max(1, int(round(self.size / max(self.frame_bytes, 1))))

    def frames(self):
        """(index, list of atom lines, bytes read so far) of every frame"""
        with open(self.path, "r", encoding="utf-8", errors="replace") as f:
            index, read = 0, 0
            while True:
                header_line = f.readline()
                if not header_line:
                    return
                if not header_line.strip():
                    read += len(header_line)
                    continue
                n = int(header_line.split()[0])
                if n != self.n_atoms:
                    raise ValueError(f"frame {index + 1} has {n} atoms instead of {self.n_atoms}")
                comment = f.readline()
                lines = [f.readline() for _ in range(n)]
                if not lines or not lines[-1]:
                    logger.warning(f"Frame {index + 1} is incomplete (end of the file): not used.")
                    return
                read += len(header_line) + len(comment) + sum(len(line) for line in lines)
                yield index, lines, read
                index += 1


def element_symbol(text):
    """'Li', 'li', 'Li1', 'LI' -> 'Li'"""
    letters = "".join(ch for ch in text if ch.isalpha())
    if not letters:
        raise ValueError(f"not an element: {text!r}")
    from ase.data import atomic_numbers
    for candidate in (letters[:2].capitalize(), letters[:1].upper()):
        if candidate in atomic_numbers:
            return candidate
    raise ValueError(f"not an element: {text!r}")


def element_mass(element):
    """kg/mol"""
    from ase.data import atomic_masses, atomic_numbers
    return float(atomic_masses[atomic_numbers[element]]) / 1000


def temperature_from_name(path):
    """MD temperature from a file or folder name ('T_550', 'T550', '550K'), or None"""
    for name in (Path(path).stem, Path(path).parent.name):
        for pattern in (r"T[_-]?(\d{2,5}(?:\.\d+)?)", r"(\d{2,5}(?:\.\d+)?)\s*K(?![a-zA-Z])"):
            match = re.search(pattern, name)
            if match:
                return float(match.group(1))
    return None


# ----------------------------------------------------------------------------------------------------------------------
# Supercell and framework
# ----------------------------------------------------------------------------------------------------------------------

def framework_mask(elements, mobile):
    return np.array([element != mobile for element in elements])


def detect_supercell(reader, structure, mobile, supercell=None):
    """Repetitions of the CIF cell in the MD box, the MD cell (rows, A) and how they were found.
    supercell: the repetitions given by the user (MD_data "supercell"), used as they are. Without a cell in the file
    and without framework atoms (e.g. a trajectory of the Li ions only), the repetitions are estimated from the extent
    of the mobile atoms in the first frame."""
    cif_cell = structure.cell
    if supercell is not None:
        reps = np.maximum(1, np.array([int(n) for n in supercell], dtype=int))
        cell = np.array(reader.cell, dtype=float) if reader.cell is not None else reps[:, None] * cif_cell
        return reps, cell, "given in MD_data"
    if reader.cell is not None:
        repeats = np.linalg.norm(reader.cell, axis=1) / np.linalg.norm(cif_cell, axis=1)
        reps = np.maximum(1, np.rint(repeats)).astype(int)
        note = "Lattice in the .xyz file"
        if np.max(np.abs(repeats - reps)) > 0.02:
            note += f" (not a whole multiple of the CIF cell: {', '.join(f'{r:.3f}' for r in repeats)})"
        return reps, np.array(reader.cell, dtype=float), note

    fw_md = framework_mask(reader.elements, mobile)
    fw_cif = framework_mask(structure.elements, mobile)
    if not fw_md.any():                                                 #only the mobile atoms: their extent
        frac = reader.first @ np.linalg.inv(cif_cell)
        extent = frac.max(axis=0) - frac.min(axis=0)
        reps = np.maximum(1, np.rint(extent)).astype(int)
        note = (f"estimated from the extent of the {mobile} atoms (no framework atoms in the trajectory; "
                f'give "supercell" in MD_data if this is wrong)')
        return reps, reps[:, None] * cif_cell, note
    ratio = fw_md.sum() / max(fw_cif.sum(), 1)
    frac = reader.first[fw_md] @ np.linalg.inv(cif_cell)
    extent = frac.max(axis=0) - frac.min(axis=0)
    n_total = int(round(ratio))
    candidates = []
    for na in range(1, n_total + 1):
        for nb in range(1, n_total + 1):
            if n_total % (na * nb):
                continue
            nc = n_total // (na * nb)
            candidates.append((float(np.sum((extent - np.array([na, nb, nc])) ** 2)), (na, nb, nc)))
    if not candidates:
        candidates = [(0.0, tuple(np.maximum(1, np.rint(extent)).astype(int)))]
    reps = np.array(min(candidates)[1], dtype=int)
    note = f"from the framework atoms ({fw_md.sum()} = {ratio:.2f} x {fw_cif.sum()} of the CIF)"
    if abs(ratio - n_total) > 0.01:
        note += "; the number of framework atoms is not a whole multiple of the CIF"
    return reps, reps[:, None] * cif_cell, note


def minimum_image(d):
    return d - np.rint(d)


def match_framework(fractional, elements, structure, mobile, unit_cell):
    """Translation (fractional, unit cell) that maps the framework of the MD (folded into the unit cell) onto the
    framework of the CIF, and the RMSD (A) of the match"""
    fw = framework_mask(structure.elements, mobile)
    cif_elements = np.array(structure.elements)[fw]
    cif_frac = structure.frac[fw] % 1.0
    md_elements = np.array(elements)
    present = [e for e in sorted(set(md_elements)) if e in set(cif_elements)]
    if not present:
        return np.zeros(3), float("nan")
    rare = min(present, key=lambda e: np.count_nonzero(cif_elements == e))
    reference = fractional[np.nonzero(md_elements == rare)[0][0]]
    best = None
    for target in cif_frac[cif_elements == rare]:
        shift = target - reference
        residuals = residual_vectors(fractional, md_elements, cif_frac, cif_elements, shift, present)
        rmsd = float(np.sqrt(np.mean(np.sum((residuals @ unit_cell) ** 2, axis=1))))
        if best is None or rmsd < best[0]:
            best = (rmsd, shift, residuals)
    rmsd, shift, residuals = best
    shift = shift + residuals.mean(axis=0)                             #refined: the mean remaining displacement
    residuals = residual_vectors(fractional, md_elements, cif_frac, cif_elements, shift, present)
    rmsd = float(np.sqrt(np.mean(np.sum((residuals @ unit_cell) ** 2, axis=1))))
    return shift % 1.0, rmsd


def framework_rmsd(fractional, elements, structure, mobile, unit_cell, shift):
    """RMSD (A) between the MD framework (folded into the unit cell) moved by a given shift and the CIF framework"""
    fw = framework_mask(structure.elements, mobile)
    cif_elements = np.array(structure.elements)[fw]
    md_elements = np.array(elements)
    present = [e for e in sorted(set(md_elements)) if e in set(cif_elements)]
    if not present:
        return float("nan")
    residuals = residual_vectors(fractional, md_elements, structure.frac[fw] % 1.0, cif_elements, shift, present)
    return float(np.sqrt(np.mean(np.sum((residuals @ unit_cell) ** 2, axis=1))))


def origin_shift(origin, md_cell, reps):
    """Shift (fractional, unit cell) for the user's origin: the point of the MD coordinates (A) at which the origin
    of the CIF cell lies"""
    return (-(np.asarray(origin, dtype=float) @ np.linalg.inv(md_cell)) * np.asarray(reps)) % 1.0


def residual_vectors(fractional, md_elements, cif_frac, cif_elements, shift, present):
    """For every MD framework atom (of an element in the CIF): fractional vector to the nearest CIF atom of its element"""
    out = []
    for element in present:
        moved = (fractional[md_elements == element] + shift) % 1.0
        targets = cif_frac[cif_elements == element]
        d = minimum_image(targets[None, :, :] - moved[:, None, :])            #(n_md, n_cif, 3)
        nearest = np.argmin(np.sum(d ** 2, axis=2), axis=1)
        out.append(d[np.arange(len(moved)), nearest])
    return np.concatenate(out) if out else np.zeros((0, 3))


# ----------------------------------------------------------------------------------------------------------------------
# Diffusion
# ----------------------------------------------------------------------------------------------------------------------

def msd_fft(x):
    """Multi-origin MSD of positions x (frames, atoms, dims): summed over dims, averaged over atoms (FFT method)"""
    n = x.shape[0]
    r = x.reshape(n, -1).astype(np.float64)
    r2 = (r * r).sum(axis=1)
    lag = np.arange(n)
    cumulative = np.concatenate([[0.0], np.cumsum(r2)])
    total_r2 = cumulative[-1]
    #sum over t of r(t)^2 + r(t+m)^2, t = 0 .. n-m-1
    s1 = ((total_r2 - cumulative[lag]) + cumulative[n - lag]) / (n - lag)
    f = np.fft.rfft(r, 2 * n, axis=0)
    s2 = np.fft.irfft(f * np.conj(f), axis=0)[:n].sum(axis=1) / (n - lag)
    return (s1 - 2 * s2) / x.shape[1]


def diffusion(unwrapped, dt_ps, cell, unit_cell):
    """D (cm^2/s) and MSD curves along a, b, c, x, y, z and isotropic ("3D"), in the format of the kMC results
    (one tunnel system "MD", one run per block)"""
    n_frames = unwrapped.shape[0]
    stride = max(1, int(np.ceil(n_frames / MSD_MAX_FRAMES)))
    x = unwrapped[::stride]
    dt = dt_ps * stride
    n = x.shape[0]
    directions = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}
    for axis, vector in zip("abc", unit_cell):
        directions[axis] = vector / np.linalg.norm(vector)
    blocks = MSD_BLOCKS if n >= 40 * MSD_BLOCKS else 1
    length = n // blocks
    lag_time = np.arange(length) * dt
    lo, hi = int(FIT_WINDOW[0] * length), max(int(FIT_WINDOW[1] * length), int(FIT_WINDOW[0] * length) + 3)
    keep = np.unique(np.linspace(0, length - 1, min(length, 400)).astype(int))       #MSD points stored
    results = {}
    for name in ["a", "b", "c", "x", "y", "z", "3D"]:
        D_blocks, curves = [], {}
        for block in range(blocks):
            part = x[block * length:(block + 1) * length]
            if name == "3D":
                msd, dims = msd_fft(part), 3
            else:
                msd, dims = msd_fft((part @ directions[name])[:, :, None]), 1
            slope = np.polyfit(lag_time[lo:hi], msd[lo:hi], 1)[0] if hi <= length else 0.0
            D_blocks.append(slope / (2 * dims) * A2_PER_PS_TO_CM2_PER_S)
            curves[f"block_{block + 1}"] = {"time": (lag_time[keep] * 1e-12).tolist(), "MSD": msd[keep].tolist()}
        D_blocks = np.array(D_blocks)
        results[name] = {"D": float(D_blocks.mean()), "sd": float(D_blocks.std(ddof=1)) if blocks > 1 else 0.0,
                         "MSD": curves}
    fit = [float(lag_time[lo] * 1e-12), float(lag_time[min(hi, length - 1)] * 1e-12)]
    return results, {"frames": int(n), "stride": stride, "dt_ps": dt, "blocks": blocks, "block_ps": length * dt,
                     "fit_window_s": fit}


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------

def default_shape(structure, mobile, spacing=DEFAULT_SPACING):
    """Grid points closest to the spacing that keep all symmetry operations of the framework"""
    host = structure.without([mobile]) if mobile in structure.elements else structure
    _, _, ops = grid_tools.symmetry(host)
    return grid_tools.default_shape(np.linalg.norm(structure.cell, axis=1), grid_tools.translation_denominators(ops),
                                    spacing=spacing)


def inspect(trajectory_file, structure, mobile, supercell=None):
    """Quick look at the first frame (for the dialog): atoms, frames, supercell, the mobile atoms"""
    reader = XYZReader(trajectory_file)
    reps, cell, note = detect_supercell(reader, structure, mobile, supercell)
    return {"n_atoms": reader.n_atoms, "frames": reader.estimated_frames(), "repeats": [int(r) for r in reps],
            "supercell_note": note, "n_mobile": reader.elements.count(mobile),
            "elements": {e: reader.elements.count(e) for e in sorted(set(reader.elements))},
            "lattice": reader.cell is not None}


def frame_selection(frames):
    """(first, last, every) as 0-based start, exclusive stop (None: to the end) and stride; 'frames' as in the
    parameters: {"first": 1-based or None, "last": 1-based inclusive or None, "every": n or None}"""
    frames = frames or {}
    first = int(frames.get("first") or 1)
    last = frames.get("last")
    every = int(frames.get("every") or 1)
    return max(0, first - 1), (int(last) if last else None), max(1, every)


def run_trajectory(sampling, progress=None, should_stop=None):
    """Free energy grid of the mobile atoms of an MD trajectory; writes the cube file and returns its path.
    progress(done, total, what): MB read; should_stop(): checked between frames (InterruptedError)"""
    from Grid_preparation.Grid_sampling.pipeline import write_cube
    from Grid_preparation.structure import read_cif

    start_time = time.time()
    CIF_file = Path(sampling["CIF_file"])
    trajectory_file = Path(sampling["trajectory_file"])
    cube_file = Path(sampling["cube_file"])
    output_folder = cube_file.parent
    output_folder.mkdir(parents=True, exist_ok=True)
    mobile = element_symbol(sampling.get("element", "Li"))
    T = float(sampling["temperature"])
    dt_fs = sampling.get("time_between_frames_fs")
    first, last, every = frame_selection(sampling.get("frames"))

    header(logger, "TRAJECTORY")
    structure = read_cif(CIF_file)
    host = structure.without([mobile]) if mobile in structure.elements else structure
    symbol, number, ops = grid_tools.symmetry(host, sampling.get("symprec", grid_tools.DEFAULT_SYMPREC))
    reader = XYZReader(trajectory_file)
    mobile_index = np.array([i for i, e in enumerate(reader.elements) if e == mobile])
    if len(mobile_index) == 0:
        raise ValueError(f"No {mobile} atoms in {trajectory_file.name} "
                         f"(elements: {', '.join(sorted(set(reader.elements)))})")
    fw_index = np.array([i for i, e in enumerate(reader.elements) if e != mobile])

    kv(logger, "Trajectory:", trajectory_file.name, f"({reader.size / 1e6:.1f} MB, about {reader.estimated_frames():,} frames)")
    kv(logger, "Atoms per frame:", reader.n_atoms, f"({len(mobile_index)} {mobile}, {len(fw_index)} framework)")
    kv(logger, "CIF file:", CIF_file.name, f"({structure.formula()})")
    kv(logger, "Space group:", f"{symbol} (No. {number})", "(framework)")
    xyz(logger, "Cell lengths (A):", structure.cellpar[:3])
    xyz(logger, "Cell angles (deg):", structure.cellpar[3:])
    kv(logger, "Temperature:", f"{T:g}", "K")
    frames_text = f"from {first + 1}" + (f" to {last}" if last else " to the end") + (f", every {every}" if every > 1 else "")
    kv(logger, "Frames:", frames_text)

    reps, md_cell, note = detect_supercell(reader, structure, mobile, sampling.get("supercell"))
    xyz(logger, "Supercell:", reps, "")
    logger.info(f"  ({note})")
    unit_cell = structure.cell
    inverse = np.linalg.inv(md_cell)

    shape = [int(n) for n in (sampling.get("grid_shape") or default_shape(structure, mobile))]
    xyz(logger, "Grid points (Na,Nb,Nc):", shape, "")
    xyz(logger, "Grid spacing (A):", grid_tools.spacing(unit_cell, shape))
    logger.info(LINE)

    # --- one pass over the frames ---
    counts = np.zeros(int(np.prod(shape)), dtype=np.int64)
    shape_arr = np.array(shape)
    reference = None                                                    #framework of the first used frame (fractional)
    displacement_sum = np.zeros((len(fw_index), 3))
    n_framework = 0
    folded_frames = []                                                  #mobile atoms, fractional in the unit cell
    unwrapped_frames = []                                               #mobile atoms, unwrapped (fractional in the MD cell)
    previous = None
    unwrapped = np.zeros((len(mobile_index), 3))
    big_jumps = 0
    used = 0
    total_mb = reader.size / 1e6
    last_report = 0.0
    for index, lines, read in reader.frames():
        if should_stop is not None and should_stop():
            raise InterruptedError
        if last is not None and index >= last:
            break
        now = time.monotonic()
        if progress is not None and now - last_report > 0.2:
            last_report = now
            progress(int(read / 1e6), max(1, int(total_mb)), "MB")
        if index < first or (index - first) % every:
            continue
        mob = reader.positions([lines[i] for i in mobile_index]) @ inverse          #fractional in the MD cell
        folded = ((mob * reps) % 1.0)                                               #fractional in the unit cell
        if len(fw_index) and (reference is None or used % FRAMEWORK_EVERY == 0):
            fw = reader.positions([lines[i] for i in fw_index]) @ inverse
            if reference is None:
                reference = fw.copy()
            displacement_sum += minimum_image(fw - reference)
            n_framework += 1
        folded_frames.append(folded.astype(np.float32))                 #shifted later (the shift needs the framework)
        if previous is not None:
            step = minimum_image(mob - previous)
            big_jumps += int(np.count_nonzero(np.linalg.norm(step @ md_cell, axis=1) > 0.25 * np.min(np.linalg.norm(md_cell, axis=1))))
            unwrapped += step
        previous = mob
        if dt_fs:
            unwrapped_frames.append(unwrapped.copy())
        used += 1
    if progress is not None:
        progress(max(1, int(total_mb)), max(1, int(total_mb)), "MB")
    if used == 0:
        raise ValueError("No frames selected (check the frames to use).")

    # --- framework: average, fold, match to the CIF ---
    framework_elements = [reader.elements[i] for i in fw_index]
    framework = (reference + displacement_sum / n_framework) * reps % 1.0 if len(fw_index) else np.zeros((0, 3))
    kv(logger, "Frames used:", f"{used:,}", f"(framework averaged over {n_framework:,})" if len(fw_index) else "")
    origin = sampling.get("origin")
    if origin is not None:                                              #given by the user: used as it is
        shift = origin_shift(origin, md_cell, reps)
        xyz(logger, "Origin of the CIF (A):", origin)
        logger.info("  (given in MD_data: the point of the MD coordinates at the origin of the CIF cell)")
        rmsd = framework_rmsd(framework, framework_elements, structure, mobile, unit_cell, shift) if len(fw_index) else None
    elif len(fw_index):                                                 #the framework is matched to the CIF
        shift, rmsd = match_framework(framework, framework_elements, structure, mobile, unit_cell)
    else:                                                               #only the mobile atoms: nothing to match
        shift, rmsd = np.zeros(3), None
        logger.warning(f'Note: no framework atoms in the trajectory: the MD box is assumed to start at the origin of '
                       f'the CIF cell (give "origin" in MD_data otherwise; check that the {mobile} sites lie where '
                       f'the CIF expects them).')
    xyz(logger, "Shift to the CIF (A):", shift @ unit_cell)
    if len(fw_index):
        kv(logger, "Framework RMSD:", f"{rmsd:.3f}", "A (time-averaged MD framework vs CIF)")
    if rmsd is not None and (not np.isfinite(rmsd) or rmsd > MATCH_WARNING):
        logger.warning(f"WARNING: the MD framework does not match the CIF well (RMSD {rmsd:.2f} A): check that the "
                       f"MD box is the CIF cell repeated {reps[0]} x {reps[1]} x {reps[2]} and that the framework is solid.")
    if big_jumps:
        logger.warning(f"Note: {big_jumps} moves of more than a quarter of the box between used frames; the MSD may be "
                       f"wrong (use more frames).")

    # --- histogram on the unit-cell grid ---
    for folded in folded_frames:
        idx = np.rint(((folded + shift) % 1.0) * shape_arr).astype(np.int64) % shape_arr
        counts += np.bincount((idx[:, 0] * shape[1] + idx[:, 1]) * shape[2] + idx[:, 2], minlength=counts.size)

    labels, n_used = grid_tools.orbit_labels(shape, ops)
    symmetric = bool(sampling.get("symmetry", True))
    averaged = counts.astype(float)
    if symmetric:
        sums = np.bincount(labels, weights=averaged, minlength=labels.size)
        sizes = np.bincount(labels, minlength=labels.size)
        averaged = sums[labels] / sizes[labels]
    with np.errstate(divide="ignore"):
        energies = -R_KJ * T * np.log(averaged / averaged.max())
    visited = averaged > 0
    energies[~visited] = WALL
    energies = energies.reshape(shape)
    kv(logger, "Counts:", f"{int(counts.sum()):,}", f"({len(mobile_index)} {mobile} x {used:,} frames)")
    kv(logger, "Visited grid points:", f"{int(visited.sum()):,}", f"of {visited.size:,} ({100 * visited.mean():.1f} %)")
    kv(logger, "Counts per visited point:", f"{counts.sum() / max(1, np.count_nonzero(counts)):.1f}", "(before symmetry)")
    kv(logger, "Symmetry averaging:", f"{n_used} of {len(ops)} operations" if symmetric else "off")
    kv(logger, "Unvisited points:", f"{WALL:g}", "kJ/mol (walls)")

    # --- files ---
    stem = CIF_file.stem
    write_cube(cube_file, energies, structure,
               f"{structure.name}: {mobile} free energy -RT ln P from {trajectory_file.name} at {T:g} K (EnGOAT)")
    structure.write_p1_cif(output_folder / f"{stem}_P1.cif")
    np.savez_compressed(output_folder / f"{stem}_trajectory.npz", counts=counts.reshape(shape),
                        averaged_counts=averaged.reshape(shape), energies=energies, repeats=reps, shift=shift,
                        framework=framework, cell=unit_cell, md_cell=md_cell)
    written = [cube_file.name, f"{stem}_P1.cif", f"{stem}_trajectory.npz", "trajectory.json"]

    D_summary = None
    if dt_fs:
        try:
            positions = np.array(unwrapped_frames) @ md_cell             #unwrapped, A
            D, info = diffusion(positions, float(dt_fs) * every / 1000, md_cell, unit_cell)   #time between used frames
            md = {"element": mobile, "temperature": T, "time_between_frames_fs": float(dt_fs), **info,
                  "D_tot": {k: {"D": v["D"], "sd": v["sd"]} for k, v in D.items()},
                  "tunnel_systems": {"MD": {"weight": 1.0, "directions": D}}}
            (output_folder / "MD_diffusion.json").write_text(json.dumps(md), encoding="utf-8")
            written.append("MD_diffusion.json")
            D_summary = md
            logger.info(LINE)
            logger.info(f"MD diffusion: {info['blocks']} block(s) of {info['block_ps']:.0f} ps, fit window "
                        f"{FIT_WINDOW[0]:.0%}-{FIT_WINDOW[1]:.0%} of a block")
            for name in ("a", "b", "c", "3D"):
                kv(logger, f"D_{name if name != '3D' else 'iso'} (cm^2/s):", f"{D[name]['D']:.3e}", f"+- {D[name]['sd']:.1e}")
        except Exception as error:                                      #the free energy grid does not need it
            logger.warning(f"MD diffusion not computed: {error.__class__.__name__}: {error}")

    info = dict(sampling, grid_shape=shape, space_group=symbol, space_group_number=number, repeats=[int(r) for r in reps],
                supercell_note=note, shift_A=[float(x) for x in shift @ unit_cell], framework_rmsd_A=rmsd,
                frames_used=used, n_mobile=len(mobile_index), visited_fraction=float(visited.mean()),
                cube_grid_shape=shape, time=round(time.time() - start_time, 2))
    if D_summary is not None:
        info["MD_D_iso_cm2_s"] = D_summary["D_tot"]["3D"]["D"]
    (output_folder / "trajectory.json").write_text(json.dumps(info, indent=4), encoding="utf-8")
    logger.info(LINE)
    kv(logger, "Files written:", written[0])
    for name in written[1:]:
        kv(logger, "", name)
    done(logger, "Trajectory processed", time.time() - start_time)
    return cube_file


def default_trajectory(trajectory_file, CIF_file, output_folder, element="Li", temperature=None, frames=None,
                       grid_shape=None, symmetry=True, time_between_frames_fs=None, supercell=None, origin=None):
    """Parameters of the trajectory route (FES_analysis.run(..., sampling=...); in input.json: the File and MD_data blocks)"""
    element = element_symbol(element)
    T = temperature if temperature is not None else temperature_from_name(trajectory_file)
    tag = f"_{T:g}K" if T is not None else ""
    parameters = {
        "trajectory_file": str(trajectory_file),
        "CIF_file": str(CIF_file),
        "element": element,
        "temperature": T,
        "frames": dict(frames or {}),
        "grid_shape": list(grid_shape) if grid_shape is not None else None,
        "symmetry": bool(symmetry),
        "time_between_frames_fs": time_between_frames_fs,
        "symprec": grid_tools.DEFAULT_SYMPREC,
        "cube_file": str(Path(output_folder) / f"{Path(CIF_file).stem}_{element}_MD{tag}.cube"),
    }
    if supercell is not None:                                           #repetitions of the CIF cell in the MD box
        parameters["supercell"] = [int(n) for n in supercell]
    if origin is not None:                                              #A: MD coordinates of the origin of the CIF cell
        parameters["origin"] = [float(x) for x in origin]
    return parameters
