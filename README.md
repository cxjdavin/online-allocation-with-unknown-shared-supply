# Reproducibility steps
1) Download taxi dataset from https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page and put into the `data` folder
2) Run the commands below to setup a uv environment, run the experiments, and generate the plots

uv venv --python=3.12

source .venv/bin/activate

uv pip install -r requirements.txt

# Run synthetic experiments
for x in 0.5 1 2; do time python run_experiment.py 1 30 10000 50 $x $x; done

# Run real-world
time python run_experiment.py 2

# Generate plot used for main paper
time python run_experiment.py 3
