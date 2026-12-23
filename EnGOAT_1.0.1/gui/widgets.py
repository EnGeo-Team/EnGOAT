"""
Small widget helpers shared by the control panel and the dialogs (one place instead of a copy in each).

    create_scroll_area(widget, max_height)   a scroll area around a panel
    set_column_widths(layout, {column: px})  minimum widths of grid layout columns (no stretch)
    make_bold(widget)
    set_button_color(button, rgb)            a colour button (rgb: 0..1)
    choose_color(current_rgb)                the colour dialog, starting at the current colour; the current colour
                                             if cancelled
"""
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QColorDialog, QScrollArea


def create_scroll_area(widget, max_height=300):
    scroll_area = QScrollArea()
    scroll_area.setWidget(widget)
    scroll_area.setWidgetResizable(True)
    scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    scroll_area.setMaximumHeight(max_height)
    return scroll_area


def set_column_widths(layout, column_widths):
    for column, width in column_widths.items():
        layout.setColumnMinimumWidth(column, width)
        layout.setColumnStretch(column, 0)


def make_bold(widget):
    font = widget.font()
    font.setBold(True)
    widget.setFont(font)


def set_button_color(button, color):
    r, g, b = (int(channel * 255) for channel in color)
    button.setStyleSheet(f"border: 1px solid #888; border-radius: 3px; background-color: rgb({r}, {g}, {b});")


def choose_color(current_color):
    try:
        initial = QColor.fromRgbF(*[float(c) for c in current_color[:3]])
    except (TypeError, ValueError):
        initial = QColor(Qt.white)
    color = QColorDialog.getColor(initial)
    return color.getRgbF()[:3] if color.isValid() else current_color
