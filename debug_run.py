r"""Open the plugin GUI without starting QGIS Desktop.

    .venv\Scripts\python debug_run.py

A small window stands in for the QGIS main window. The plugin adds its toolbar button and menu
entry there, and its dialog is opened right away. Errors are printed with their full traceback
and do not end the run, so the dialog can still be used after one. Close both windows to stop.

The venv makes the "qgis" package importable (see qgis-plugin-sdk). The code is loaded straight
from src, so changes only need a new run.
"""

from __future__ import annotations

import faulthandler
import importlib.util
import signal
import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Final

import qgis.utils  # noqa: F401  Also installs QGIS's import check, which rejects PyQt5
from qgis.core import Qgis, QgsApplication
from qgis.PyQt.QtCore import PYQT_VERSION_STR, QT_VERSION_STR, QLocale, QSettings, QTimer
from qgis.PyQt.QtWidgets import QLabel, QMainWindow

if TYPE_CHECKING:
    from types import ModuleType, TracebackType

    from qgis.PyQt.QtGui import QAction

_ROOT: Final[Path] = Path(__file__).resolve().parent
_SRC: Final[Path] = _ROOT / "src"
# Kept apart from the profile of an installed QGIS
_PROFILE: Final[Path] = _ROOT / ".temp" / "debug_profile"
# Folder name of the plugin inside the release zip
_PACKAGE: Final[str] = "mlp_ia_suite"


class DebugIface:
    """The part of QgisInterface that the plugin uses. Anything else raises AttributeError."""

    def __init__(self, window: QMainWindow) -> None:
        self._window = window
        self._toolbar = window.addToolBar("Plugins")
        self._menu = window.menuBar().addMenu("Plugins")

    def mainWindow(self) -> QMainWindow:
        return self._window

    def addToolBarIcon(self, action: QAction) -> None:
        self._toolbar.addAction(action)

    def removeToolBarIcon(self, action: QAction) -> None:
        self._toolbar.removeAction(action)

    def addPluginToMenu(self, _name: str, action: QAction) -> None:
        self._menu.addAction(action)

    def removePluginMenu(self, _name: str, action: QAction) -> None:
        self._menu.removeAction(action)


def _print_exception(kind: type[BaseException], error: BaseException, trace: TracebackType | None) -> None:
    # Without a hook of our own, PyQt aborts the process on an error inside a slot
    print("\n--- Error in plugin ---", file=sys.stderr)
    traceback.print_exception(kind, error, trace)
    sys.stderr.flush()


def _print_log(message: str, tag: str, level: Qgis.MessageLevel) -> None:
    if level in (Qgis.MessageLevel.Warning, Qgis.MessageLevel.Critical):
        print(f"[QGIS {level.name}] {tag}: {message}", file=sys.stderr, flush=True)


def _start_qgis() -> QgsApplication:
    _PROFILE.mkdir(parents=True, exist_ok=True)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(_PROFILE))

    app = QgsApplication([], True, str(_PROFILE))
    app.setOrganizationName("QGIS")
    app.setApplicationName("debug_run")
    app.initQgis()
    app.messageLog().messageReceived[str, str, Qgis.MessageLevel].connect(_print_log)
    # QGIS Desktop writes this at startup and the plugin reads it
    QSettings().setValue("locale/userLocale", QLocale().name())

    # Registers the gdal: and grass: algorithms
    sys.path.append(str(Path(app.pkgDataPath()) / "python" / "plugins"))
    from processing.core.Processing import Processing

    Processing.initialize()
    return app


def _import_plugin() -> ModuleType:
    """Import src under the name the plugin has once it is installed."""
    spec = importlib.util.spec_from_file_location(_PACKAGE, _SRC / "__init__.py", submodule_search_locations=[str(_SRC)])
    if spec is None or spec.loader is None:
        raise ImportError(f"No plugin found in {_SRC}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_PACKAGE] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    faulthandler.enable()  # Prints the Python stack if QGIS or Qt crashes
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl+C works while the GUI is open

    app = _start_qgis()
    sys.excepthook = _print_exception
    print(f"QGIS {Qgis.version()} | Qt {QT_VERSION_STR} | PyQt {PYQT_VERSION_STR} | Python {sys.version.split()[0]}", flush=True)

    window = QMainWindow()
    window.setWindowTitle("MLP_IA_Suite debug run")
    window.setCentralWidget(QLabel("Use the toolbar button to open the plugin again.\nErrors appear in the console."))
    window.resize(420, 160)
    iface = DebugIface(window)

    try:
        plugin = _import_plugin().classFactory(iface)
        plugin.initGui()
    except Exception:
        print("\n--- The plugin could not be loaded ---", file=sys.stderr)
        traceback.print_exc()
        return 1

    window.show()
    QTimer.singleShot(0, plugin.run)
    exit_code = app.exec()

    plugin.unload()
    return exit_code


if __name__ == "__main__":
    main_result = main()
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(main_result)
