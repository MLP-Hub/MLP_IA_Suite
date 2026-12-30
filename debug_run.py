"""Open the plugin GUI without QGIS Desktop"""

import faulthandler
import os
import shutil
import sys
import traceback
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from qgis.core import QgsApplication
from qgis.PyQt.QtCore import QSettings
from qgis.testing import start_app, stop_app


@contextmanager
def bootstrap_qgis() -> Generator[QgsApplication]:
    faulthandler.enable()  # prints the Python stack if QGIS or Qt crashes

    app = start_app(cleanup=False)
    try:
        QSettings().setValue("locale/userLocale", "en")  # the plugin reads this on startup

        # Registers the GDAL and GRASS tools
        sys.path.append(str(Path(app.pkgDataPath()) / "python" / "plugins"))
        from processing.core.Processing import Processing

        Processing.initialize()

        # Without this, an error in a button handler can end the process
        sys.excepthook = lambda *error: traceback.print_exception(*error)
        yield app
    finally:
        stop_app()
        # This will clear up almost all of the temporary data. profiles\default\user-history.db will remain
        shutil.rmtree(os.environ["QGIS_CUSTOM_CONFIG_PATH"], ignore_errors=True)


def main() -> None:
    with bootstrap_qgis():
        from src import classFactory

        plugin = classFactory(None)
        plugin.first_start = True  # normally set by initGui()
        plugin.run()


if __name__ == "__main__":
    main()