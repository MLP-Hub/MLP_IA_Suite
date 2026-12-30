# Mountain Image Analysis Suite (MIAS)
__QGIS plugin for analysing ground-based oblique images__ 

[![QGIS 4](https://img.shields.io/badge/QGIS-4-blue.svg)](https://www.qgis.org/en/site/forusers/download.html)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![GNU License](https://img.shields.io/badge/License-GNU-green.svg)](https://www.gnu.org/licenses/gpl-3.0.en.html)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.12587817.svg)](https://doi.org/10.5281/zenodo.12587817)

Reference: Wright, C., Bone, C., Mathews, D., Tricker, J., Wright, B., and Higgs, E. (2024) Mountain Image Analysis Suite (MIAS): A new plugin for converting oblique images to landcover maps in QGIS. *Transactions in GIS*.[doi.org/10.1111/tgis.13229](doi.org/10.1111/tgis.13229)

## Overview
This plugin contains four tools for analysing ground-based oblique images. The final product is a classified and spatially referenced viewshed representing the landscape shown in the photograph. MIAS harnesses PyLC (Python Landscape Classifier) available independently [here](https://github.com/MLP-Hub/pylc_mlp). The training dataset is sampled from the [Mountain Legacy Project](https://mountainlegacy.ca) repeat photography collection hosted at the [University of Victoria](https://www.uvic.ca).

## Installation

### Windows Users
Install the latest version of QGIS through the OSGeo4W installer from [here](https://qgis.org/en/site/forusers/alldownloads.html#osgeo4w-installer). From the OSGeo4W installer, select Express install. Choose QGIS 4, GDAL, and GRASS GIS from the option menu. 

### MacOS Users
Install the latest version of QGIS [here](https://qgis.org/en/site/forusers/download.html).

### Installing the Plugin
> [!IMPORTANT]
> **ZIP download currently not working!**
From the Code menu (green button) on the [GitHub page](https://github.com/MLP-Hub/MLP_IA_Suite), select Download ZIP.
From the Plugins menu in QGIS, choose Manage and Install Plugins, then Install from ZIP. Upload the ZIP file that you just downloaded from GitHub.
MIAS relies on some Python packages that do not come installed with QGIS. Once you installed the plugin, qpip might pop up and prompt you to decide if conflicts exist. Everything works out of the box if you don't see a dialog.

## Usage
A video tutorial for MIAS is available [here](https://youtu.be/y0ASg9S3Up8).
Example data and written instructions can be downloaded [here](https://doi.org/10.5683/SP3/PR368H).

## Development

> [!IMPORTANT]
> While the plugin can run on any OS within QGIS, the development requires Windows to allow for debugging!

Install uv and poethepoet on your system: `pip install uv poethepoet --upgrade`, clone this repository and run `uv sync` inside of it. The repository is now set up. Try it and run `debug_run.py`!

To build a release for QGIS run `poe build` and take the ZIP from `dist/`.


## Release

Add a Git tag (eg. `v0.2.0`) and push it to origin. Then, a workflow will start and publish it as repository artifact right on the landing page of the repository. Older versions will be available as well.
