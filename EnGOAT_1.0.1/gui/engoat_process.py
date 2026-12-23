"""
The EnGOAT calculation (FES_analysis package), run in a separate process (started by gui/engoat_runner.py).

EnGOAT is pure Python: in a thread of the GUI process it would hold the Python interpreter (GIL)
almost all the time and the window would hardly respond until the calculation is finished.
In its own process it runs on its own CPU core and the GUI stays fully responsive.

Everything is sent to the GUI through a multiprocessing queue as plain Python data / NumPy arrays:

    ("log", text)                               one log line
    ("sampling", done, total)                   grid sampling of a CIF file: points calculated (at most 5 times per second)
    ("level", level, level_min, level_max)      after every explored energy level
    ("kMC_step", {...})                         during the kMC random walks (at most 5 times per second)
    ("stage", name, data)                       "cube", "levels", "TuTraSt", "kMC" (see progress())
    ("finished", status, message)               status: "finished", "stopped" or "failed"

run_kMC_simulations is the process of Diffusion > Run kMC simulations: only "log", "kMC_step", "stage" "kMC" and
"finished" (kMC on the results that are already shown).

If the parameters contain "sampling" (File > New calculation > From CIF file), FES_analysis.run computes the energy grid
first (Grid_preparation/Grid_sampling/pipeline.py, section GRID SAMPLING of the EnGOAT log) and then analyses the cube file written by it.

This module does not import Qt, so the process starts quickly.
"""
import json
import logging
import time
import traceback

import numpy as np


class QueueLogHandler(logging.Handler):
    """Sends every EnGOAT log line to the GUI"""

    def __init__(self, queue):
        super().__init__()
        self.queue = queue

    def emit(self, record):
        self.queue.put(("log", self.format(record) + "\n"))


def progress_sender(queue):
    """progress(stage, payload) of FES_analysis.run: sends the results to the GUI (see the top of this module)"""
    from FES_analysis import data as EnGOAT_data_model

    def as_json(obj):
        """Same structure as after json.dump / json.load of EnGOAT_data.json"""
        return json.loads(json.dumps(obj, cls=EnGOAT_data_model.NumpyEncoder))

    last_message = [0.0]                                                #Time of the last progress message

    def progress(stage, payload):
        """Called by EnGOAT whenever a part of the results is ready"""

        if stage == "level":
            queue.put(("level", payload["level"], payload["level_min"], payload["level_max"]))
            return

        if stage == "sampling":
            now = time.monotonic()
            if now - last_message[0] >= 0.2 or payload["done"] == payload["total"]:
                last_message[0] = now
                queue.put(("sampling", payload["done"], payload["total"], payload.get("what", "points")))
            return

        if stage == "kMC_step":
            now = time.monotonic()
            if now - last_message[0] >= 0.2:                            #A live progress line does not need more
                last_message[0] = now
                queue.put(("kMC_step", dict(payload)))
            return

        if stage == "cube":
            data = {"atoms": as_json(payload["atoms"]), "metadata": as_json(payload["metadata"])}

        elif stage == "levels":
            data = {"level_matrix": np.array(payload["level_matrix"]), "metadata": as_json(payload["metadata"]),
                    "energy_matrix": np.array(payload["energy_matrix"]) if payload.get("energy_matrix") is not None else None}

        elif stage == "TuTraSt":
            data = {"EnGOAT_data": as_json(payload["EnGOAT_data"]),
                    "matrices": {key: np.array(payload["matrices"][key]) for key in ("Basin", "TS", "Tunnel")}}

        elif stage == "kMC":
            data = {"kMC_data": as_json(payload["kMC_data"]), "temperature": payload["temperature"]}

        else:
            return

        queue.put(("stage", stage, data))

    return progress


def run_EnGOAT(parameters, queue, stop_event):
    """Entry point of the EnGOAT process"""

    try:
        import FES_analysis
        progress = progress_sender(queue)
    except Exception:
        queue.put(("finished", "failed", traceback.format_exc()))
        return

    try:
        FES_analysis.run(**{key: value for key, value in parameters.items() if key != "source"}, console=False, log_handler=QueueLogHandler(queue),
                   stop_event=stop_event, progress=progress)
        queue.put(("finished", "finished", ""))
    except FES_analysis.EnGOATCancelled:
        queue.put(("finished", "stopped", ""))
    except Exception:
        queue.put(("finished", "failed", traceback.format_exc()))


def run_kMC_simulations(parameters, queue, stop_event):
    """Entry point of the process of Diffusion > Run kMC simulations: kMC on the results in parameters["output_dir"]
    (FES_analysis/kMC.py, run_on_results). parameters: output_dir, temperatures, kMC_steps, kMC_runs, particle_mass.
    The log goes to the GUI and to kmc.log next to the results."""

    logger = logging.getLogger("EnGOAT")
    handlers = []
    try:
        import os
        from FES_analysis import kMC
        from FES_analysis.data import DATA_FILE, EnGOATCancelled
        progress = progress_sender(queue)
        folder = parameters["output_dir"]
        handlers = [QueueLogHandler(queue), logging.FileHandler(os.path.join(folder, kMC.LOG_FILE), mode="a", encoding="utf-8")]
        for handler in handlers:
            handler.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    except Exception:
        queue.put(("finished", "failed", traceback.format_exc()))
        return

    try:
        kMC.run_on_results(os.path.join(folder, DATA_FILE), parameters["temperatures"], int(parameters["kMC_steps"]),
                           int(parameters["kMC_runs"]), float(parameters["particle_mass"]), input_name="EnGOAT application",
                           stop_event=stop_event,
                           progress=lambda T, T_data: progress("kMC", {"temperature": T, "kMC_data": {T: T_data}}),
                           step_progress=lambda T, tunnel_ID, run, N_runs, step, N_steps: progress("kMC_step", {
                               "temperature": T, "tunnel_system": tunnel_ID, "run": run, "N_runs": N_runs,
                               "step": step, "N_steps": N_steps}))
        queue.put(("finished", "finished", ""))
    except EnGOATCancelled:
        queue.put(("finished", "stopped", ""))
    except Exception:
        queue.put(("finished", "failed", traceback.format_exc()))
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
