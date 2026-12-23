"""
Animations of the 3D view: played in the window (▶) or saved as GIF files (File > Export data).

    TuTraSt         the flooding of the selected layer from the lowest level up to its level: the objects shown when
                    ▶ is pressed grow (Project.start_playback); the other layers, atoms and the isosurface stay
    Isosurface      the isosurface level by level: ▶ up to the level of the isosurface slider, the GIF up to the level
                    of the selected layer

A frame is shown by a function frame(step) of the main window; the same function is used for playing and
for the GIF, so the GIF shows exactly what the window shows (all layers, camera, colors, view mode).
"""
from PySide6.QtWidgets import QApplication, QProgressDialog
from PySide6.QtCore import Qt, QTimer

import numpy as np


LEVELS_INTERVAL = 300           #ms between two frames in the window (TuTraSt)
ISOSURFACE_INTERVAL = 200       #ms between two frames in the window (isosurface)
HOLD_LAST = 1500                #ms the last frame stays in the window before everything is restored
GIF_FRAME_TIME = 250            #ms per frame in the GIF (the last frame is shown 3 x longer)
MAX_FRAMES = 150                #more levels: every n-th level is shown


def level_steps(low, high):
    """Levels of the animation (at most MAX_FRAMES, always ending at the final level)"""
    every = max(1, int(np.ceil((high - low + 1) / MAX_FRAMES)))
    steps = list(range(low, high + 1, every))
    if steps[-1] != high:
        steps.append(high)
    return steps


class Player:
    """Plays an animation in the window: frame(step) for each step, one after the other.
    The next frame is scheduled only when the last one has been drawn, so slow frames are not skipped."""

    def __init__(self, steps, frame, interval, finished=None, hold=None):
        self.steps = list(steps)
        self.frame = frame
        self.interval = interval
        self.hold = interval if hold is None else hold                  #time the last frame stays
        self.finished = finished
        self.index = 0
        self.running = False

    def start(self, start_index=0):
        self.index = start_index
        self.running = True
        self.next()

    def next(self):
        if not self.running:
            return None
        if self.index >= len(self.steps):
            self.stop()
            return None
        self.frame(self.steps[self.index])
        self.index += 1
        QTimer.singleShot(self.interval if self.index < len(self.steps) else self.hold, self.next)
        return None

    def stop(self):
        if not self.running:
            return None
        self.running = False
        if self.finished is not None:
            self.finished()
        return None


def save_gif(path, viewer, steps, frame, frame_time, parent=None, title="Saving the GIF"):
    """Show every step (frame(step)), take a picture of the 3D view and write all pictures to a GIF file.
    Returns True if the GIF was written (False: cancelled)."""
    from PIL import Image

    progress = QProgressDialog(title + "...", "Cancel", 0, len(steps), parent)
    progress.setWindowModality(Qt.WindowModal)
    progress.setMinimumDuration(0)

    images = []
    for i, step in enumerate(steps):
        if progress.wasCanceled():
            return False
        frame(step)
        viewer.plotter.render()
        QApplication.processEvents()
        images.append(Image.fromarray(np.asarray(viewer.plotter.screenshot(None, return_img=True))))
        progress.setValue(i + 1)

    progress.close()
    if not images:
        return False

    durations = [frame_time] * len(images)
    durations[-1] = 3 * frame_time                          #the result stays a little longer before the loop starts again
    palette = [image.convert("RGB").quantize(colors=255) for image in images]
    palette[0].save(path, save_all=True, append_images=palette[1:], duration=durations, loop=0, optimize=False)
    return True
