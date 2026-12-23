"""
Background shown while no structure is loaded: the EnGOAT logo (faint) with the name and a hint.
The logo (gui/resources/logo.png: black on transparent) is scaled with the window.
"""
from pathlib import Path

from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QPainter, QPixmap, QFont, QColor, QIcon
from PySide6.QtWidgets import QWidget

RESOURCES = Path(__file__).resolve().parent / "resources"
LOGO_FILE = RESOURCES / "logo.png"
ICON_FILE = RESOURCES / "icon.png"


def app_icon():
    """Window icon (the logo), or an empty icon if the file is missing"""
    return QIcon(str(ICON_FILE)) if ICON_FILE.exists() else QIcon()


class WelcomeWidget(QWidget):
    LOGO_OPACITY = 0.10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.logo = QPixmap(str(LOGO_FILE)) if LOGO_FILE.exists() else None

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor("#ffffff"))

        width, height = self.width(), self.height()
        text_height = max(60, int(0.16 * height))

        if self.logo is not None and not self.logo.isNull():
            #Logo in the upper part, as large as fits in 60 % of the height
            box_h = 0.62 * height
            scale = min(box_h / self.logo.height(), 0.8 * width / self.logo.width())
            w, h = self.logo.width() * scale, self.logo.height() * scale
            top = max(10.0, (height - text_height - h) / 2)
            painter.setOpacity(self.LOGO_OPACITY)
            painter.drawPixmap(QRectF((width - w) / 2, top, w, h), self.logo, QRectF(self.logo.rect()))
            text_top = top + h + 10
        else:
            text_top = (height - text_height) / 2

        painter.setOpacity(0.35)
        title_font = QFont()
        title_font.setPointSize(28)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(QColor("#000000"))
        painter.drawText(QRectF(0, text_top, width, text_height * 0.55), Qt.AlignHCenter | Qt.AlignVCenter, "EnGOAT")

        hint_font = QFont()
        hint_font.setPointSize(10)
        painter.setFont(hint_font)
        painter.drawText(QRectF(0, text_top + text_height * 0.55, width, text_height * 0.35),
                         Qt.AlignHCenter | Qt.AlignTop, "File  >  New calculation   |   File  >  Open results")
        painter.end()
