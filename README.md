FlareShapeletFilter
==================

Project contents
----------------
After extracting the source archive, the project directory has the following
structure:

.
|-- README.txt
|-- LICENSE
|-- requirements.txt
|-- data/
|   |-- agn_coverage_cache.csv
|   |-- biggap_per_lc.csv
|   |-- biggap_width_hist.csv
|   `-- magerr_hist_per_bin.csv
`-- model/
    |-- build_simulated_dataset.py
    |-- config.py
    |-- model.py
    |-- preflight.py
    |-- simulate_lightcurves.py
    |-- train_model.py
    `-- trend_pipeline.py

The model/ directory contains the model implementation and scripts for data
simulation, preprocessing, training, and evaluation. The data/ directory
contains empirical coverage, gap, and photometric-error summary tables used
by the simulation and preprocessing procedures.

Pre-generated dataset
---------------------
The Zenodo record also provides data.pkl as a separate file. Download data.pkl
and place it in the project directory, or provide its location through the 
--data argument of model/train_model.py.

Installation and use
--------------------
Install the required Python packages from the project directory:

    python -m pip install -r requirements.txt

Set the experiment parameters in model/config.py according to the associated
manuscript before running the training script. For example:

    python model/train_model.py --data data.pkl --epochs <N> --patience <N>

Availability, citation, and license
-----------------------------------
Source code: https://github.com/yrh-astro/FlareShapeletFilter

Please cite the associated manuscript and this archived software release
when using the code. The software is distributed under the MIT License;
see LICENSE for the license terms.
