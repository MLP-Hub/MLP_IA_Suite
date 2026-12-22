import tomllib
from pathlib import Path


def bake_requirements(pyproject_toml: str, tmp_requirements_txt: str) -> None:
    tmp_requirements = Path(tmp_requirements_txt)
    tmp_requirements.parent.mkdir(parents=True, exist_ok=True)
    pyproject_toml = Path(pyproject_toml).read_text("utf-8")
    deps = tomllib.loads(pyproject_toml)["project"]["dependencies"]
    tmp_requirements.write_text("\\n".join(deps) + "\\n", "utf-8")


def clean_requirements(tmp_requirements_txt: str) -> None:
    Path(tmp_requirements_txt).unlink(missing_ok=True)
