"""
Multi-particle correction of a single-particle energy grid (Ionic TuTraSt idea, Gustafsson et al., JCTC 2024, 20, 18),
from a grid Monte Carlo simulation of the ions.

    E_sp(r)     single-particle grid (one probe ion in the host; after interpolation), kJ/mol
    supercell   the unit cell repeated until every lattice plane distance is >= MIN_WIDTH (12 A)
    system      N ions in the supercell (N = loading per unit cell x number of cells), on the grid points
    energy      U = sum_i E_sp(r_i) + sum_i<j phi(r_i - r_j)
    phi         ion-ion pair potential, tabulated once for every grid offset of the supercell:
                    Coulomb with Ewald summation (all periodic images, no cutoff, neutralising background)
                    + Lennard-Jones (UFF Li-Li), minimum image
                The reciprocal part of the Ewald sum is one FFT on the supercell grid; the real-space part is short
                ranged (only the nearest image). A move then costs N - 1 table lookups.
    MC          Metropolis, NVT at temperature T:
                    local moves     displacement by a few grid points; acceptance exp(-beta dU)
                    jump moves      to any grid point, drawn with probability ~ exp(-beta E_sp); acceptance
                                    exp(-beta dU_ion-ion) (E_sp cancels with the proposal), so ions cross barriers
    histogram   the positions of all N ions are counted every cycle, folded into the unit cell (all supercell
                images) and averaged over the symmetry orbits of the grid:
                    F(r) = -kT ln P(r)          dF(r) = F(r) - E_sp(r)
                Every simulated ion is the observed ion among the N - 1 others, so this is the one-ion free energy at
                loading N. Points the ions never visit (no counts) are hard walls: F = F_min + WALL.
    correction  E(r) = E_sp(r) + dF(r) = F(r), shifted so that the minimum is 0

Chains: the sampling is split over independent Markov chains run in parallel (one process each, default one per
core with one core left free, at most MAX_CHAINS). Every chain starts from its own random configuration, equilibrates
(at least MIN_EQUILIBRATION cycles; adjusts the local step size), then samples its share of the cycles; the counts of
all chains are added. A cycle is max(20, number of ions) moves (as in RASPA).

Memory: a chain holds a few arrays of the size of the supercell grid (CHAIN_MEMORY float64 values per point). Fewer
chains are run than asked for if they would not fit into the free memory together (available_memory).
"""
import logging
import math
import multiprocessing
import os
import queue as queue_module
import time

import numpy as np

from Grid_preparation import grid as grid_tools

try:                                            #SciPy FFT (the pair table): faster
    from scipy.fft import irfftn
except ImportError:                             #NumPy FFT
    def irfftn(a, s=None, axes=None):
        return np.fft.irfftn(a, s=s, axes=axes)

logger = logging.getLogger("EnGOAT.sampling")

COULOMB = 1389.35458            #kJ/mol A e^-2 (e^2 / 4 pi eps0)
R_KJ = 8.314462618e-3           #kJ/(mol K)
MIN_WIDTH = 12.0                #A, smallest lattice plane distance of the supercell
EQUILIBRATION = 0.1             #fraction of the cycles of a chain before sampling starts
MIN_EQUILIBRATION = 10000       #cycles: at least, in every chain (fewer: the ions are not yet spread over the sites)
MAX_CHAINS = 8                  #independent Markov chains run in parallel (one process each)
JUMP_FRACTION = 0.1             #fraction of jump moves (Boltzmann-weighted moves anywhere: few are accepted)
PHI_CAP = 1.0e4                 #kJ/mol, pair energies above this are capped (overlap: never accepted / exp = 0)
LOCAL_STEP = 1.0                #A, starting maximum displacement of local moves
WALL = grid_tools.WALL_ENERGY   #kJ/mol above the lowest free energy: points the ions never visited (hard walls,
                                #as the points inside atoms of the grid sampling)
CHAIN_MEMORY = 6                #supercell-sized float64 arrays a chain needs at most (pair table while it is built)
MEMORY_USE = 0.7                #fraction of the free memory the chains may use together

DEFAULTS = {"temperature": 1000.0, "charge": 0.5, "cycles": 100000, "supercell": MIN_WIDTH}

#Li-Li Lennard-Jones (UFF: x1 = 2.451 A, D1 = 0.025 kcal/mol)
LJ = {"Li": (2.451 / 2 ** (1 / 6), 0.025 * 4.184)}



def pair_table(shape, supercell_cell, charge, sigma, epsilon):
    """phi[n] (kJ/mol): energy of two ions whose grid offset is n (supercell grid of `shape`), all periodic images.
    Built axis by axis (broadcasting), so that only a few arrays of the grid's size exist at a time."""
    S = np.array(shape)
    L = np.asarray(supercell_cell, dtype=float)                         #rows: supercell vectors
    V = abs(np.linalg.det(L))
    h = np.linalg.norm(L, axis=1) / S                                    #grid spacing along a, b, c
    k_nyquist = math.pi / float(h.max())
    alpha = k_nyquist / math.sqrt(40.0)                                  #exp(-k^2/4alpha^2) <= exp(-10) at the grid's highest k

    def on_grid(x, y, z, vectors):
        """|x a + y b + z c|^2 on the grid (x, y, z: 1D coordinates along the three axes; rows of vectors: a, b, c)"""
        r2 = np.zeros((len(x), len(y), len(z)))
        for i in range(3):
            component = (x * vectors[0, i])[:, None, None] + (y * vectors[1, i])[None, :, None] + (z * vectors[2, i])[None, None, :]
            component *= component
            r2 += component
        return r2

    # Reciprocal space: (4 pi / V) sum_k exp(-k^2 / 4 alpha^2) / k^2 exp(i k.r) on the grid = inverse FFT.
    # F is real and even in k, so half of the last axis is enough (inverse real FFT).
    B = 2 * math.pi * np.linalg.inv(L).T                                 #reciprocal vectors (rows)
    m = [np.fft.fftfreq(s) * s for s in S]
    F = on_grid(m[0], m[1], m[2][:S[2] // 2 + 1], B)                     #k^2
    F[0, 0, 0] = 1.0                                                     #k = 0 (the only k with k^2 = 0): set to 0 below
    k2 = F.copy()
    F *= -1.0 / (4 * alpha ** 2)
    np.exp(F, out=F)
    F /= k2
    del k2
    F[0, 0, 0] = 0.0
    reciprocal = irfftn(F, s=tuple(S), axes=(0, 1, 2))
    reciprocal *= (4 * math.pi / V) * float(np.prod(S))
    del F

    # Real space and LJ: nearest image of every offset (the supercell is >= 12 A, erfc(alpha r) is short ranged)
    frac = [np.arange(s) / s for s in S]
    frac = [f - np.round(f) for f in frac]
    r = np.full(tuple(S), np.inf)
    for shift in np.ndindex(3, 3, 3):
        np.minimum(r, on_grid(frac[0] + shift[0] - 1, frac[1] + shift[1] - 1, frac[2] + shift[2] - 1, L), out=r)
    np.sqrt(r, out=r)
    r[0, 0, 0] = 1.0                                                     #two ions on one grid point: PHI_CAP below

    s6 = sigma / r
    s6 **= 6
    phi = s6 * s6
    phi -= s6
    phi *= 4 * epsilon
    del s6
    if charge:
        from scipy.special import erfc
        coulomb = erfc(alpha * r)
        coulomb /= r
        coulomb += reciprocal
        coulomb += -math.pi / (alpha ** 2 * V)                           #neutralising background (constant)
        coulomb *= COULOMB * charge ** 2
        phi += coulomb
        del coulomb
    del r, reciprocal
    np.minimum(phi, PHI_CAP, out=phi)
    phi[0, 0, 0] = PHI_CAP                                               #two ions on one grid point: forbidden
    return phi, alpha


class GridMC:
    """N ions on the points of a periodic supercell grid"""

    def __init__(self, E_sp, repeats, cell, n_ions, T, charge, sigma, epsilon, rng):
        self.E_uc = np.asarray(E_sp, dtype=float)
        self.unit_shape = np.array(self.E_uc.shape)
        self.repeats = np.array(repeats)
        self.S = self.unit_shape * self.repeats
        self.beta = 1.0 / (R_KJ * T)
        self.T = T
        self.rng = rng
        self.n = n_ions
        supercell = np.asarray(cell, dtype=float) * self.repeats[:, None]
        self.phi, self.alpha = pair_table(self.S, supercell, charge, sigma, epsilon)
        self.phi_flat = self.phi.ravel()
        Sa, Sb, Sc = self.S
        self.strides = np.array([Sb * Sc, Sc, 1])
        Ma, Mb, Mc = self.unit_shape
        self.unit_strides = np.array([Mb * Mc, Mc, 1])

        # Jump proposals: grid points of the unit cell with probability ~ exp(-beta E_sp), in a random cell image
        w = np.exp(-self.beta * (self.E_uc - self.E_uc.min())).ravel()
        self.jump_cdf = np.cumsum(w) / w.sum()
        self.jump_E = self.E_uc.ravel()

        h = np.linalg.norm(np.asarray(cell, dtype=float), axis=1) / self.unit_shape
        self.step = np.maximum(1, np.round(LOCAL_STEP / h)).astype(int)  #grid points per axis
        self.pos = np.zeros((0, 3), dtype=np.int64)
        self.accepted = {"local": [0, 0], "jump": [0, 0]}

    # --- helpers ---

    def draw_jump(self):
        flat = int(np.searchsorted(self.jump_cdf, self.rng.random()))
        q = np.array(np.unravel_index(min(flat, len(self.jump_cdf) - 1), tuple(self.unit_shape)))
        return q + self.unit_shape * self.rng.integers(0, self.repeats)

    def interaction(self, p, others):
        """sum of phi between grid point p and the ions `others` (array of grid points)"""
        if len(others) == 0:
            return 0.0
        d = (p - others) % self.S
        return float(self.phi_flat[d @ self.strides].sum())

    def insert_all(self):
        """Initial configuration: ions inserted one by one at jump-proposal points without overlap"""
        #At low T the jump distribution sits on a few points; the ions are then placed with a flatter distribution
        #(at least 2000 K, then all points below E_min + 200 kJ/mol). Equilibration moves them where they belong.
        E = (self.E_uc - self.E_uc.min()).ravel()
        cdfs = [self.jump_cdf]
        for w in (np.exp(-E / (R_KJ * max(self.T, 2000.0))), (E < 200.0).astype(float)):
            cdfs.append(np.cumsum(w) / w.sum())
        positions = []
        for _ in range(self.n):
            placed = False
            for cdf in cdfs:
                for _attempt in range(3000):
                    flat = min(int(np.searchsorted(cdf, self.rng.random())), len(cdf) - 1)
                    p = np.array(np.unravel_index(flat, tuple(self.unit_shape))) + self.unit_shape * self.rng.integers(0, self.repeats)
                    if self.interaction(p, np.array(positions, dtype=np.int64).reshape(-1, 3)) < 0.5 * PHI_CAP:
                        positions.append(p)
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                raise RuntimeError("Could not place the ions on the grid without overlap (loading too high?).")
        self.pos = np.array(positions, dtype=np.int64).reshape(-1, 3)

    def moves(self, m):
        """m Metropolis moves (one cycle); the random numbers are drawn together"""
        rng = self.rng
        pos, S, strides, phi_flat, E_flat = self.pos, self.S, self.strides, self.phi_flat, self.E_uc.ravel()
        unit, unit_strides = self.unit_shape, self.unit_strides
        beta, phi_self = self.beta, self.phi_flat[0]
        ions = rng.integers(self.n, size=m)
        jumps = rng.random(m) < JUMP_FRACTION
        steps = rng.integers(-self.step, self.step + 1, size=(m, 3))
        uniforms = rng.random(m)
        accepted = self.accepted
        for k in range(m):
            i = ions[k]
            old = pos[i].copy()
            if jumps[k]:
                new = self.draw_jump()
                dE_site = 0.0                                           #cancels with the proposal probability
                kind = "jump"
            else:
                new = (old + steps[k]) % S
                dE_site = E_flat[(new % unit) @ unit_strides] - E_flat[(old % unit) @ unit_strides]
                kind = "local"
            # Pair energies of new and old with all ions in one table lookup; ion i itself is then taken out
            # (with itself at old: phi(0); with old seen from new: phi(new - old))
            U_new = phi_flat[((new - pos) % S) @ strides].sum() - phi_flat[((new - old) % S) @ strides]
            U_old = phi_flat[((old - pos) % S) @ strides].sum() - phi_self
            dU = dE_site + U_new - U_old
            counter = accepted[kind]
            counter[1] += 1
            if dU <= 0 or uniforms[k] < math.exp(-beta * dU):
                pos[i] = new
                counter[0] += 1

    def adjust_step(self):
        """During equilibration: local acceptance towards 40 %"""
        a, n = self.accepted["local"]
        if n > 200:
            ratio = a / n
            if ratio < 0.3:
                self.step = np.maximum(1, self.step - 1)
            elif ratio > 0.5:
                self.step = np.minimum(self.unit_shape // 2, self.step + 1)
            self.accepted["local"] = [0, 0]

def fold_images(field, repeats, unit_shape, how="mean"):
    """Supercell field -> unit cell: mean (or sum) over the cell images"""
    Ma, Mb, Mc = unit_shape
    Ra, Rb, Rc = repeats
    images = field.reshape(Ra, Ma, Rb, Mb, Rc, Mc)
    return images.sum(axis=(0, 2, 4)) if how == "sum" else images.mean(axis=(0, 2, 4))


def orbit_average(field, orbit):
    """Mean of a unit-cell field over every symmetry orbit (orbit: label of every grid point, C order)"""
    if orbit is None:
        return field
    labels = np.asarray(orbit).ravel()
    mean = np.bincount(labels, weights=field.ravel(), minlength=field.size) / np.maximum(np.bincount(labels, minlength=field.size), 1)
    return mean[labels].reshape(field.shape)


def fold(field, repeats, unit_shape, orbit):
    """Supercell field -> unit cell (mean over the cell images), averaged over the symmetry orbits"""
    return orbit_average(fold_images(field, repeats, unit_shape), orbit)


def free_energy(n, T):
    """-kT ln P from the counts n of the grid points; points without counts are hard walls (WALL above the lowest)"""
    F = np.full(n.shape, np.inf)
    visited = n > 0
    if visited.any():
        F[visited] = -R_KJ * T * np.log(n[visited] / n.sum())
        F[~visited] = F[visited].min() + WALL
    else:
        F[:] = 0.0
    return F


def available_memory():
    """Free physical memory in bytes (None if it cannot be found out)"""
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                           [(name, ctypes.c_ulonglong) for name in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                                    "ullAvailPageFile", "ullTotalVirtual",
                                                                    "ullAvailVirtual", "ullAvailExtendedVirtual")]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return int(status.ullAvailPhys)
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def chains_in_memory(n_chains, n_points):
    """At most n_chains chains that fit into the free memory together (at least 1). Returns (chains, memory of one
    chain in bytes, free memory in bytes or None)."""
    per_chain = CHAIN_MEMORY * 8 * int(n_points)
    free = available_memory()
    if free is None:
        return n_chains, per_chain, None
    return max(1, min(n_chains, int(MEMORY_USE * free // per_chain))), per_chain, free


def default_chains():
    """Independent Markov chains run in parallel: one per core (one core left free), at most MAX_CHAINS"""
    return max(1, min(MAX_CHAINS, (os.cpu_count() or 2) - 1))


def run_chain(setup, cycles, n_equilibration, seed, progress=None, should_stop=None):
    """One Markov chain (from its own random start): equilibration (local step adjusted), then sampling.
    setup: (E_sp, repeats, cell, n_ions, T, charge, sigma, epsilon). progress(done) in cycles; should_stop() -> stop.
    Returns the unit cell results, summed over the cell images: {"counts", "accepted", "alpha"}"""
    E_sp, repeats, cell, n_ions, T, charge, sigma, epsilon = setup
    mc = GridMC(E_sp, repeats, cell, n_ions, T, charge, sigma, epsilon, np.random.default_rng(seed))
    if n_ions > 0:
        mc.insert_all()
    moves_per_cycle = max(20, n_ions)
    counts = np.zeros(tuple(mc.S))                                      #histogram of the ion positions
    total = n_equilibration + cycles
    for cycle in range(total):
        if n_ions > 0:
            mc.moves(moves_per_cycle)
        if cycle < n_equilibration:
            mc.adjust_step()
            if cycle == n_equilibration - 1:
                mc.accepted = {"local": [0, 0], "jump": [0, 0]}
        else:
            np.add.at(counts, tuple(mc.pos.T), 1.0)
        if cycle % 10 == 0 or cycle == total - 1:
            if progress is not None:
                progress(cycle + 1)
            if should_stop is not None and should_stop():
                raise InterruptedError("Multi-particle correction stopped.")
    return {"counts": fold_images(counts, repeats, mc.unit_shape, "sum"), "accepted": mc.accepted, "alpha": mc.alpha}


def chain_process(index, setup, cycles, n_equilibration, seed, done, stop, results):
    """A chain in its own process: progress in done[index], results (or the error) into the results queue. Stops
    when asked (stop event) or when the process that started it is gone."""
    parent = multiprocessing.parent_process()

    def should_stop():
        return stop.is_set() or (parent is not None and not parent.is_alive())

    def progress(cycle):
        done[index] = cycle

    try:
        results.put((index, run_chain(setup, cycles, n_equilibration, seed, progress, should_stop)))
    except InterruptedError:
        results.put((index, None))
    except Exception as error:
        results.put((index, error))


def run_chains(setup, n_chains, cycles, n_equilibration, seeds, progress, should_stop):
    """n_chains chains in parallel processes; returns their results in order. Falls back to running them one after
    the other in this process if processes cannot be started."""
    context = multiprocessing.get_context("spawn")
    current = multiprocessing.current_process()
    daemon = current._config.get("daemon")              #the EnGOAT process is a daemon: allow it children here
    current._config["daemon"] = False
    try:
        done = context.Array("l", n_chains, lock=False)
        stop = context.Event()
        results = context.Queue()
        processes = [context.Process(target=chain_process, daemon=True,
                                     args=(i, setup, cycles, n_equilibration, seeds[i], done, stop, results))
                     for i in range(n_chains)]
        for process in processes:
            process.start()
    except Exception as error:                          #no processes: the chains one after the other, here
        logger.info(f"Parallel chains not available ({error}); running them one after the other.")
        outputs = []
        for i in range(n_chains):
            outputs.append(run_chain(setup, cycles, n_equilibration, seeds[i],
                                     lambda cycle, i=i: progress(i * (n_equilibration + cycles) + cycle), should_stop))
        return outputs
    finally:
        if daemon is not None:
            current._config["daemon"] = daemon

    outputs = [None] * n_chains
    received = 0
    try:
        while received < n_chains:
            try:
                index, output = results.get(timeout=0.2)
                if isinstance(output, MemoryError):
                    raise RuntimeError(f"Monte Carlo chain {index + 1} ran out of memory ({output}). Use fewer MC chains, "
                                       f"less interpolation or a smaller min cell length.")
                if isinstance(output, Exception):
                    raise RuntimeError(f"Monte Carlo chain {index + 1} failed: {output}")
                if output is None:
                    raise InterruptedError("Multi-particle correction stopped.")
                outputs[index] = output
                received += 1
            except queue_module.Empty:
                if any(not p.is_alive() and outputs[i] is None for i, p in enumerate(processes)) and results.empty():
                    time.sleep(0.5)                                     #a result may still be on its way
                    if results.empty():
                        raise RuntimeError("A Monte Carlo chain ended unexpectedly.")
            if progress is not None:
                progress(int(sum(done)))
            if should_stop is not None and should_stop():
                raise InterruptedError("Multi-particle correction stopped.")
    except BaseException:
        stop.set()
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
        raise
    for process in processes:
        process.join(timeout=5)
    return outputs


def correction(E_sp, cell, loading, T=1000.0, charge=0.5, cycles=100000, orbit=None, sigma=None, epsilon=None,
               seed=None, progress=None, should_stop=None, min_width=MIN_WIDTH, chains=None):
    """dF(r) (kJ/mol) on the grid of E_sp; logs the MULTI-PARTICLE CORRECTION block.

    loading     ions per unit cell (N); N x cells ions are simulated in the supercell
    cycles      sampling cycles in total (all chains; the equilibration of every chain comes on top)
    chains      independent Markov chains, run in parallel (None: default_chains()); every chain starts from its own
                random configuration, equilibrates (EQUILIBRATION of its share, at least MIN_EQUILIBRATION cycles)
                and samples cycles / chains cycles; their counts are added
    min_width   smallest lattice plane distance of the supercell (A)
    orbit       optional symmetry orbit label of every grid point (C order): the counts are averaged over each orbit
    progress(done, total) in cycles; should_stop() checked every 10 cycles (InterruptedError)"""
    from FES_analysis.logformat import kv

    start = time.time()
    repeats = grid_tools.supercell_repeats(cell, float(min_width or MIN_WIDTH))
    n_cells = int(np.prod(repeats))
    n_ions = int(loading) * n_cells
    if sigma is None or epsilon is None:                                #default: UFF Li-Li
        sigma, epsilon = LJ["Li"]
    n_chains = max(1, int(chains)) if chains else default_chains()
    n_chains = min(n_chains, max(1, int(cycles) // 100))                #at least 100 sampling cycles per chain
    S = np.array(np.shape(E_sp)) * np.array(repeats)
    asked = n_chains
    n_chains, per_chain, free = chains_in_memory(n_chains, np.prod(S))
    chain_cycles = int(math.ceil(int(cycles) / n_chains))
    n_equilibration = max(MIN_EQUILIBRATION, int(math.ceil(EQUILIBRATION * chain_cycles / (1 - EQUILIBRATION))))
    total = n_chains * (chain_cycles + n_equilibration)
    seeds = np.random.SeedSequence(seed).spawn(n_chains)
    # Single-particle energies far above the minimum (points inside atoms: 1e5 kJ/mol from the grid sampling, but
    # other programs write up to 1e40) are capped at WALL above it: the ions never go there either way, and
    # E_sp + dF then stays exact in floating point (with E_sp = 1e40, E_sp + (F - E_sp) would lose F completely)
    E_uc = np.asarray(E_sp, dtype=float)
    E_uc = np.minimum(E_uc, E_uc.min() + WALL)
    setup = (E_uc, repeats, np.asarray(cell, dtype=float), n_ions, float(T), float(charge),
             float(sigma), float(epsilon))

    kv(logger, "Loading:", f"{loading} per cell", f"({n_ions} ions in the supercell; F = -kT ln P of their positions)")
    kv(logger, "Supercell:", " x ".join(map(str, repeats)),
       f"({' x '.join(map(str, S))} grid points; lattice planes >= {float(min_width or MIN_WIDTH):g} A apart)")
    kv(logger, "Charge:", f"{charge:g}", "e (Coulomb with Ewald summation)" if charge else "e (no Coulomb)")
    kv(logger, "Probe-probe LJ:", f"sigma {sigma:.3f} A", f"epsilon {epsilon:.4f} kJ/mol")
    kv(logger, "Temperature:", f"{T:g}", "K")
    kv(logger, "MC chains:", n_chains, f"(in parallel; each {n_equilibration} equilibration + {chain_cycles} sampling cycles)")
    if n_chains < asked:
        logger.info(f"Fewer MC chains than {asked}: one needs about {per_chain / 2 ** 30:.1f} GB of memory, "
                    f"{free / 2 ** 30:.1f} GB is free.")
    if free is not None and per_chain > MEMORY_USE * free:
        logger.warning(f"A Monte Carlo chain needs about {per_chain / 2 ** 30:.1f} GB of memory, but only "
                       f"{free / 2 ** 30:.1f} GB is free: it may fail. Use less interpolation or a smaller min cell length.")
    kv(logger, "MC cycles:", f"{n_chains * chain_cycles}", "sampled in total (local and jump moves)")

    def chain_progress(done):
        if progress is not None:
            progress(min(done, total), total)

    if n_chains == 1:
        outputs = [run_chain(setup, chain_cycles, n_equilibration, seeds[0], chain_progress, should_stop)]
    else:
        outputs = run_chains(setup, n_chains, chain_cycles, n_equilibration, seeds, chain_progress, should_stop)
    if charge:
        kv(logger, "Ewald alpha:", f"{outputs[0]['alpha']:.3f}", "1/A (reciprocal part on the grid)")

    # The chains together; every unit cell image is an equivalent sample; averaged over the orbits
    n = orbit_average(sum(output["counts"] for output in outputs), orbit)   #counts of a unit cell point (all images)
    visited = n > 0
    dF = free_energy(n, T) - E_uc if visited.any() else np.zeros_like(E_uc)     #no ions: no correction
    kv(logger, "Histogram:", f"{int(n.sum())} counts", f"({100 * visited.mean():.1f} % of the points visited)")
    kv(logger, "Unvisited points:", int(np.count_nonzero(~visited)), f"(walls, {WALL:g} kJ/mol above the minimum)")
    dF -= dF[visited].min() if visited.any() else 0.0                   #0 at the lowest visited point

    local = [sum(output["accepted"]["local"][k] for output in outputs) for k in (0, 1)]
    jump = [sum(output["accepted"]["jump"][k] for output in outputs) for k in (0, 1)]
    kv(logger, "Acceptance:", f"local {100 * local[0] / max(local[1], 1):.0f} %",
       f"jump {100 * jump[0] / max(jump[1], 1):.0f} %")
    near = (E_uc < E_uc.min() + 100) & visited
    if near.any():
        kv(logger, "Correction range:", f"{dF[near].max():.2f}", "kJ/mol (visited points < 100 kJ/mol above the minimum)")
    kv(logger, "Time:", f"{time.time() - start:.1f}", "s")
    return dF


# ----------------------------------------------------------------------------------------------------------------------
# A cube file -> the corrected cube file (the step of the workflow; FES_analysis/EnGOAT_engine.py, run_multiparticle.py)
# ----------------------------------------------------------------------------------------------------------------------

def parameters_with_defaults(parameters, probe=None, probe_parameters=None):
    """The parameters of the correction (the multiparticle block of input.json) with the defaults filled in: charge,
    sigma and epsilon_K of the probe (Grid_preparation/probes.py; the cube route names it in the block, "probe", default Li),
    temperature, cycles and supercell of DEFAULTS"""
    from Grid_preparation.probes import PROBES, probe_definition

    parameters = {key: value for key, value in dict(parameters or {}).items() if value is not None}
    name = probe or parameters.get("probe") or "Li"
    if name not in PROBES:
        raise ValueError(f"Unknown probe {name!r} (one of {', '.join(PROBES)})")
    probe_mp = probe_definition(name, probe_parameters).get("multiparticle", {})
    for key in ("charge", "sigma", "epsilon_K"):
        if key not in parameters and probe_mp.get(key) is not None:
            parameters[key] = probe_mp[key]
    if "sigma" not in parameters or "epsilon_K" not in parameters:
        raise ValueError(f"The probe {name} has no probe-probe Lennard-Jones parameters: give sigma and epsilon_K.")
    parameters.setdefault("charge", 0.0)
    for key in ("temperature", "cycles", "supercell"):
        parameters.setdefault(key, DEFAULTS[key])
    if parameters.get("loading") is None:
        raise ValueError("The multi-particle correction needs the loading (ions per unit cell).")
    return parameters


def correct_cube(cube_file, parameters, E_unit="kJ/mol", output_dir=None, orbit=None, symmetry=False, cube_data=None,
                 save=True, progress=None, should_stop=None):
    """Multi-particle correction of the energy grid of a cube file (section MULTI-PARTICLE CORRECTION of the log).

    cube_file   the single-particle grid (its header is copied to the files written)
    parameters  the multiparticle block of input.json with the defaults filled in (parameters_with_defaults):
                loading, charge, sigma (A), epsilon_K (K), temperature, cycles, supercell, chains, seed, interpolation
    E_unit      energy unit of the cube file (the files written use it too)
    output_dir  where <cube name>_multiparticle.cube and <cube name>_correction.cube are written (default: the
                folder of the cube file)
    orbit       symmetry orbit label of every grid point (C order), e.g. Grid_preparation.Grid_sampling.pipeline.grid_orbits for a CIF;
                symmetry=True: from the atoms of the cube file instead (FES_analysis/symmetry.py, needs spglib)
    cube_data   (atoms, grid, energies) of the cube file if read already (energies relative to grid["E_min"],
                kJ/mol, e.g. symmetry-averaged); grid is updated (interpolation, new minimum)
    progress(done, total) in MC cycles; should_stop(): InterruptedError when it returns True

    Returns (atoms, grid, energies, written): the corrected energies relative to the new grid["E_min"] (kJ/mol), and
    the paths of the files written."""
    from FES_analysis import Read_cube_data
    from FES_analysis.cube_files import interpolate_grid, write_derived_cube
    from FES_analysis.logformat import done, header, kv

    start = time.time()
    output_dir = os.path.abspath(output_dir or os.path.dirname(os.path.abspath(cube_file)))
    os.makedirs(output_dir, exist_ok=True)
    if cube_data is None:
        cube_data = Read_cube_data.Read_cube_data(cube_file, E_unit)
    atoms, grid, energies = cube_data

    header(logger, "MULTI-PARTICLE CORRECTION")
    kv(logger, "Single-particle grid:", os.path.basename(cube_file))
    n_insert = int(parameters.get("interpolation", 0) or 0)
    if n_insert > 0:                                                    #a finer grid for the Monte Carlo (and the rest)
        energies = interpolate_grid(cube_file, grid, energies, n_insert, E_unit, output_dir, save)
    shape = tuple(int(n) for n in grid["shape"])
    cell = np.asarray(grid["vectors"], dtype=float) * np.array(shape, dtype=float)[:, None]
    if orbit is None and symmetry:
        from FES_analysis import symmetry as symmetry_tools
        orbit = symmetry_tools.grid_orbits(atoms, grid, energies)
        if orbit is None:
            logger.warning("No symmetry orbits (spglib missing, or no operation fits the grid): no orbit averaging.")
    if orbit is not None:
        kv(logger, "Symmetry orbits:", int(len(np.unique(orbit))), f"of {np.size(orbit)} grid points (counts averaged)")

    dF = correction(energies, cell, loading=int(parameters["loading"]), T=float(parameters["temperature"]),
                    charge=float(parameters["charge"]), cycles=int(parameters["cycles"]), orbit=orbit,
                    sigma=float(parameters["sigma"]), epsilon=float(parameters["epsilon_K"]) * R_KJ,
                    seed=parameters.get("seed"), progress=progress, should_stop=should_stop,
                    min_width=float(parameters["supercell"]), chains=parameters.get("chains"))

    corrected = energies + dF
    shift = float(corrected.min())                                      #keep the grid minimum at 0
    E_min_sp = grid["E_min"]
    grid["E_min"] = E_min_sp + shift
    written = []
    if save:
        derived_grid = grid if n_insert > 0 else None
        written = [write_derived_cube(cube_file, corrected + E_min_sp, E_unit, output_dir, "multiparticle",
                                      "with the multi-particle correction of EnGOAT", grid=derived_grid),
                   write_derived_cube(cube_file, dF, E_unit, output_dir, "correction",
                                      "multi-particle correction dF of EnGOAT", grid=derived_grid)]
        kv(logger, "Files written:", os.path.basename(written[0]))
        kv(logger, "", os.path.basename(written[1]))
    kv(logger, "Minimum energy:", f"{grid['E_min']:.4f}", "kJ/mol (with the correction)")
    done(logger, "Multi-particle correction", time.time() - start)
    return atoms, grid, corrected - shift, written
