"""
File and folder dialogs that start in the folder used last (kept between sessions, QSettings "paths/last_folder"),
and the default output folder of a calculation.

    open_file(parent, title, filters, start="")     -> path or ""     (start: a folder or file to begin with;
    open_folder(parent, title, start="")            -> path or ""      empty: the folder used last)
    save_file(parent, title, name, filters, start="") -> path or ""
    default_output_folder(input_file)               <folder of the file>/<file name without extension>
"""
import os
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog

SETTINGS_KEY = "paths/last_folder"


def last_folder():
    try:
        folder = QSettings("EnGOAT", "EnGOAT").value(SETTINGS_KEY, "")
    except Exception:
        folder = ""
    return folder if folder and os.path.isdir(folder) else os.path.expanduser("~")


def remember(path):
    """Remember the folder of a chosen file (or the chosen folder) for the next dialog"""
    if not path:
        return
    folder = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    try:
        QSettings("EnGOAT", "EnGOAT").setValue(SETTINGS_KEY, folder)
    except Exception:
        pass


def _start(start):
    start = str(start or "")
    if start and os.path.isfile(start):
        start = os.path.dirname(start)
    return start if start and os.path.isdir(start) else last_folder()


def open_file(parent, title, filters, start=""):
    path, _ = QFileDialog.getOpenFileName(parent, title, _start(start), filters)
    remember(path)
    return path


def open_folder(parent, title, start=""):
    folder = QFileDialog.getExistingDirectory(parent, title, _start(start))
    remember(folder)
    return folder


def save_file(parent, title, name, filters, start=""):
    path, _ = QFileDialog.getSaveFileName(parent, title, os.path.join(_start(start), name), filters)
    remember(path)
    return path


def default_output_folder(input_file):
    """<folder of the input file>/<its name>: the files of the grid preparation and the EnGOAT results"""
    path = Path(input_file)
    return str(path.parent / path.stem)
