from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, override
from zipfile import ZIP_DEFLATED, ZipFile

from dunamai import Style, Version
from pyproject_parser import PyProject

if TYPE_CHECKING:
    from pyproject_parser.type_hints import ProjectDict


_LOGGER: Final[logging.Logger] = logging.getLogger(__name__)


class _Source(ABC):
    @abstractmethod
    def get_files(self) -> Sequence[tuple[Path, Path, str | None]]:
        raise NotImplementedError


class _DirectorySource(_Source):
    def __init__(self, directory: Path) -> None:
        self._directory: Path = directory

    @override
    def get_files(self) -> Sequence[tuple[Path, Path, str | None]]:
        return [(file, file.relative_to(self._directory), None) for file in sorted(self._directory.rglob("*")) if file.is_file() and "__pycache__" not in file.parts]


class _FileSource(_Source):
    def __init__(self, file: Path, arc_path: Path) -> None:
        self._file: Path = file
        self._arc_path: Path = arc_path

    @override
    def get_files(self) -> Sequence[tuple[Path, Path, str | None]]:
        return [(self._file, self._arc_path, None)]


def _zip_directory(sources: _Source | list[_Source], archive: Path, root: Path | None = None) -> None:
    """Zip the contents of source into archive, under an optional top-level folder named root."""
    if root is None:
        root = Path(".")
    if isinstance(sources, _Source):
        sources = [sources]
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "w", ZIP_DEFLATED) as zf:
        for source in sources:
            for file, arc_path, content in source.get_files():
                if content is None:
                    zf.write(file, str(root / arc_path))
                else:
                    zf.writestr(zinfo_or_arcname=str(root / arc_path), data=content)


def _get_requirements_txt(project: ProjectDict) -> _Source:
    class _RequirementsTxtSource(_Source):
        @override
        def get_files(self) -> Sequence[tuple[Path, Path, str | None]]:
            deps = project["dependencies"]
            path = Path("requirements.txt")
            return [(path, path, "\n".join(str(dep) for dep in deps) + "\n")]

    return _RequirementsTxtSource()


_VERSION_REGEX: re.Pattern[str] = re.compile(r"^version=.*$", re.MULTILINE)


def _get_metadata_txt(metadata_txt: Path, version: str) -> _Source:
    class _PluginMetadataTxtSource(_Source):
        @override
        def get_files(self) -> Sequence[tuple[Path, Path, str | None]]:
            metadata = metadata_txt.read_text(encoding="utf-8")
            path = Path("metadata.txt")
            return [(path, path, _VERSION_REGEX.sub(f"version={version}", metadata))]

    return _PluginMetadataTxtSource()


def _get_version(project: ProjectDict) -> str:
    if "dynamic" in project and"version" in project["dynamic"]:
        return Version.from_git().serialize(style=Style.Pep440, dirty=True)
    version = project.get("version")
    if version is None:
        raise ValueError("[project] version is not specified in pyproject.toml")
    return str(version)


def build_qgis_plugin() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pyproject_toml = Path("pyproject.toml")
    if not pyproject_toml.exists():
        raise FileNotFoundError(f"Required file not found: {pyproject_toml.resolve()}")
    parsed_pyproject_toml = PyProject.load(pyproject_toml)
    project_info = parsed_pyproject_toml.project
    if project_info is None:
        raise ValueError("[project] block is not specified in pyproject.toml")
    version = _get_version(project_info)

    metadata_txt = Path("metadata.txt")
    if not metadata_txt.exists():
        raise FileNotFoundError(f"Required file not found: {metadata_txt.resolve()}")
    _LOGGER.info("Collecting %s and injecting current version: %s", metadata_txt, version)
    readme_md = Path("README.md")
    if not readme_md.exists():
        raise FileNotFoundError(f"Required file not found: {readme_md.resolve()}")
    _LOGGER.info("Collecting %s", readme_md)
    changelog_md = Path("CHANGELOG.md")
    
    source = [
        _DirectorySource(Path("src")),  # TODO: configurable & filter
        _FileSource(readme_md, readme_md),
        _get_requirements_txt(project_info),
        _get_metadata_txt(metadata_txt, version)
    ]
    if changelog_md.exists():
        _LOGGER.info("Collecting %s", changelog_md)
        source.append(_FileSource(changelog_md, changelog_md))
    else:
        _LOGGER.info("%s not found  -  SKIPPED", changelog_md)
    output = Path("dist") / f"{project_info['name']}-{version}.zip"
    _zip_directory(
        sources=source,
        archive=output,
        root=Path(project_info["name"].replace("-", "_"))
    )
    _LOGGER.info("Build successful: %s", output)
