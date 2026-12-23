"""
Runs an EnGOAT calculation in a separate process and streams its results to a Project.

    EnGOAT process (gui/engoat_process.py)            Project (GUI)
    ----------------------------------------------    ------------------------------------------
    (CIF file: grid sampling) -> "sampling"        -> progress bar, live line
    cube file read            -> "cube"     stage  -> load_cube_data()      atoms, bonds, unit cell
    energy step final         -> "levels"   stage  -> load_level_data()     isosurfaces
    every explored level      -> "level"           -> progress bar
    TuTraSt analysis finished -> "TuTraSt"  stage  -> load_TuTraSt_data()   basins, TS, tunnel systems
    each kMC temperature done -> "kMC"      stage  -> load_kMC_data()       Diffusion menu
    log lines                 -> "log"             -> EnGOAT output panel

EnGOATRun(project, parameters, kMC_only=True): Diffusion > Run kMC simulations, kMC on the results already shown
(gui/engoat_process.py, run_kMC_simulations): only "kMC" stages.

The process converts the results into exactly the form of EnGOAT_data.json (string keys, lists), so a
streamed project and a project loaded from EnGOAT_data.json are identical. The GUI polls the queue
with a timer and handles one loading stage per timer tick, so the window is redrawn between stages.
"""
import multiprocessing
import queue as queue_module

from PySide6.QtCore import QObject, QTimer, Signal

from gui.engoat_process import run_EnGOAT, run_kMC_simulations


POLL_INTERVAL = 50                                  #ms between two looks at the queue
MP_CONTEXT = multiprocessing.get_context("spawn")   #Same behaviour on Windows, Linux and macOS (no fork of the GUI)


class EnGOATRun(QObject):
    """One EnGOAT calculation streaming into one Project (owned by the project: project.run)"""

    log = Signal(str)
    live = Signal(str)                              #live line at the end of the output (kMC progress); "" removes it
    progress = Signal(str, int, int)                #status text, value, maximum (maximum 0 = busy indicator)
    finished = Signal(str, str)                     #status, message

    def __init__(self, project, parameters, kMC_only=False):
        super().__init__()
        self.project = project
        self.parameters = parameters
        self.kMC_only = kMC_only
        self.name = "kMC" if kMC_only else "EnGOAT"                #in the status bar
        self.status = "ready"
        self.last_progress = ("", 0, 0)            #Last status text, value, maximum (shown when switching tabs)

        self.queue = MP_CONTEXT.Queue()
        self.stop_event = MP_CONTEXT.Event()
        self.process = None

        self.timer = QTimer(self)
        self.timer.setInterval(POLL_INTERVAL)
        self.timer.timeout.connect(self.poll)

        self.N_temperatures = len(parameters.get("temperatures", [])) if parameters.get("run_kMC") or kMC_only else 0
        self.N_kMC_done = 0

        self.progress.connect(lambda text, value, maximum: setattr(self, "last_progress", (text, value, maximum)))

    def start(self):
        self.status = "running"
        if self.kMC_only:
            self.progress.emit(f"kMC simulations (0/{self.N_temperatures} temperatures)...", 0, self.N_temperatures)
        else:
            self.progress.emit("Starting EnGOAT...", 0, 0)
        target = run_kMC_simulations if self.kMC_only else run_EnGOAT
        self.process = MP_CONTEXT.Process(target=target, args=(self.parameters, self.queue, self.stop_event), daemon=True)
        self.process.start()
        self.timer.start()

    def is_running(self):
        return self.status in ("running", "stopping")

    def stop(self, wait=False):
        """Ask EnGOAT to stop (at the next energy level / kMC checkpoint).
        wait=True: wait for the process to end (killed after 10 s), e.g. when the tab is closed."""
        if self.is_running():
            if self.status == "running":
                self.status = "stopping"
                self.stop_event.set()
                self.progress.emit("Stopping...", 0, 0)

        if wait and self.process is not None:
            self.timer.stop()
            for _ in range(100):
                self.drain()                                #a process cannot end while its queue is full
                self.process.join(0.1)
                if not self.process.is_alive():
                    break
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(1)
            if self.is_running():
                self.status = "stopped"

    def drain(self):
        """Discard everything still in the queue"""
        try:
            while True:
                self.queue.get_nowait()
        except (queue_module.Empty, OSError, ValueError):
            pass

    # --- GUI side ---

    def poll(self):
        """Handle the messages of the EnGOAT process: all log lines, at most one loading stage per tick"""
        while True:
            try:
                message = self.queue.get_nowait()
            except queue_module.Empty:
                break

            kind = message[0]

            if kind == "log":
                if self.project.live_line:
                    self.set_live("")                       #the log line of a finished run replaces the live line
                self.on_log(message[1])

            elif kind == "level":
                self.on_level(*message[1:])

            elif kind == "sampling":
                self.on_sampling(*message[1:])

            elif kind == "kMC_step":
                self.on_kMC_step(message[1])

            elif kind == "stage":
                self.on_stage(message[1], message[2])
                return                                      #let Qt draw this stage before the next one

            elif kind == "finished":
                self.on_finished(message[1], message[2])
                return

        if self.process is not None and not self.process.is_alive() and self.is_running() and self.queue.empty():
            self.on_finished("failed", f"The {self.name} process ended unexpectedly (exit code {self.process.exitcode}).")

    def on_log(self, text):
        self.project.log_text += text
        self.log.emit(text)

    def set_live(self, text):
        self.project.live_line = text
        self.live.emit(text)

    def on_kMC_step(self, p):
        """Live progress of the current kMC random walk (shown below the log, replaced by every update)"""
        if self.status != "running":
            return
        fraction = p["step"] / p["N_steps"]
        bar = "#" * int(30 * fraction) + "-" * (30 - int(30 * fraction))
        self.set_live(f"    T = {p['temperature']} K | tunnel system {p['tunnel_system']} | run {p['run']}/{p['N_runs']} "
                      f"[{bar}] {p['step']:,}/{p['N_steps']:,} steps ({100 * fraction:.0f} %)")
        self.progress.emit(f"kMC T = {p['temperature']} K, tunnel system {p['tunnel_system']}, run {p['run']}/{p['N_runs']}",
                           p["step"], p["N_steps"])

    def on_sampling(self, done, total, what="points"):
        """Progress of the grid sampling of a CIF file (before EnGOAT starts)"""
        if self.status != "running":
            return
        import time
        fraction = done / total if total else 1.0
        bar = "#" * int(30 * fraction) + "-" * (30 - int(30 * fraction))
        now = time.monotonic()
        if getattr(self, "sampling_start", None) is None or done < getattr(self, "sampling_done", 0) \
                or what != getattr(self, "sampling_what", what):
            self.sampling_start, self.sampling_first = now, done                #first progress message of this grid
        self.sampling_done = done
        self.sampling_what = what
        remaining = ""
        if done > self.sampling_first and done < total and now - self.sampling_start > 2:   #remaining time from the rate so far
            seconds = (now - self.sampling_start) / (done - self.sampling_first) * (total - done)
            remaining = f", about {seconds / 60:.0f} min left" if seconds >= 90 else f", about {seconds:.0f} s left"
        title = {"points": "Grid sampling", "MB": "Reading the trajectory"}.get(what, "Multi-particle correction")
        self.set_live(f"    {title} [{bar}] {done:,}/{total:,} {what} ({100 * fraction:.0f} %{remaining})")
        self.progress.emit(f"{title}: {done:,}/{total:,} {what}", done, total)

    def on_stage(self, stage, data):
        if self.status == "stopping" and not (self.kMC_only and stage == "kMC"):     #(a finished temperature is saved)
            return

        if stage == "cube":
            self.project.load_cube_data(data["atoms"], data["metadata"])
            self.progress.emit("Analysing the energy grid...", 0, 0)

        elif stage == "levels":
            self.project.load_level_data(data["level_matrix"], data["metadata"], data.get("energy_matrix"))

        elif stage == "TuTraSt":
            self.project.load_TuTraSt_data(data["EnGOAT_data"], data["matrices"])
            if self.N_temperatures and self.project.tunnel_systems:
                self.progress.emit(f"kMC simulations (0/{self.N_temperatures} temperatures)...", 0, self.N_temperatures)
            else:
                self.progress.emit("Writing the results...", 0, 0)

        elif stage == "kMC":
            self.project.load_kMC_data(data["kMC_data"])
            self.N_kMC_done += 1
            self.progress.emit(f"kMC simulations ({self.N_kMC_done}/{self.N_temperatures} temperatures)...",
                               self.N_kMC_done, self.N_temperatures)

    def on_level(self, level, level_min, level_max):
        if self.status == "running":
            self.progress.emit(f"TuTraSt: energy level {level} of {level_max}", level - level_min + 1, level_max - level_min)

    def on_finished(self, status, message):
        self.timer.stop()
        self.status = status
        self.set_live("")
        if self.process is not None:
            self.process.join(5)

        if status == "finished":
            self.progress.emit(f"{self.name} finished", 1, 1)
        elif status == "stopped":
            self.progress.emit(f"{self.name} was stopped", 0, 1)
        else:
            self.progress.emit(f"{self.name} failed", 0, 1)
            self.on_log(f"\nError while running {self.name}:\n" + message)
        self.finished.emit(status, message)
