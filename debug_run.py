"""Open the plugin GUI without QGIS Desktop"""

import faulthandler
import sys
import traceback
from pathlib import Path

from qgis.core import Qgis, QgsApplication
from qgis.PyQt.QtCore import QSettings


def print_log(message: str, tag: str, level: Qgis.MessageLevel) -> None:
    if level in (Qgis.MessageLevel.Warning, Qgis.MessageLevel.Critical):
        print(f"[QGIS {level.name}] {tag}: {message}", file=sys.stderr, flush=True)


def bootstrap_qgis() -> QgsApplication:
    faulthandler.enable()  # prints the Python stack if QGIS or Qt crashes

    app = QgsApplication([], True)
    app.initQgis()
    app.messageLog().messageReceived[str, str, Qgis.MessageLevel].connect(print_log)
    QSettings().setValue("locale/userLocale", "en")  # the plugin reads this on startup

    # Registers the GDAL and GRASS tools
    sys.path.append(str(Path(app.pkgDataPath()) / "python" / "plugins"))
    from processing.core.Processing import Processing

    Processing.initialize()

    # Without this, an error in a button handler can end the process
    sys.excepthook = lambda *error: traceback.print_exception(*error)
    return app


def main() -> None:
    app = bootstrap_qgis()  # keep the reference, QGIS shuts down without it

    from src import classFactory

    plugin = classFactory(None)
    plugin.first_start = True  # normally set by initGui()
    plugin.run()


if __name__ == "__main__":
    main()
