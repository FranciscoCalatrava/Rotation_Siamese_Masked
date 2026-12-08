#!/usr/bin/env python3
"""
Generate bash commands to run experiments in parallel.

- Uses two dictionaries:
    * FIXED_PARAMS:   arguments that stay constant
    * VARIABLE_PARAMS: arguments with a list of values (cartesian product)
- Prints commands like:
    python main.py --arg1 ... --arg2 ... &

- After launching MAX_PARALLEL commands, prints:
    wait

Edit FIXED_PARAMS, VARIABLE_PARAMS, MAIN_SCRIPT and MAX_PARALLEL as needed.
"""

import itertools
import shlex
import sys
from pathlib import Path
current_dir = Path(__file__).parent.parent.parent# Go up to RotationContrastive root
print(current_dir)
sys.path.append(str(current_dir))

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

data_path = "./"
output_path = "Experiment10/results"

# Name of your training script
MAIN_SCRIPT = Path("Experiment10/src/finetuning.py")   # change to your real file, e.g. "train.py"

# How many jobs you want to run in parallel before a "wait"
MAX_PARALLEL = 20  # put your desired "every X steps" here

# Arguments that stay fixed across all runs
FIXED_PARAMS = {
    "data_path": data_path,          # REQUIRED: change this
    "output_path": output_path,         # REQUIRED: change this
    "epochs": 200,
    "batch_size": 512,
    "learning_rate": 0.0005,
    "device": "cuda:0",
    "max_angle_deg": 30.0,
    "weight_decay": 0.00001,
    "early_stopping": 30,
    "num_workers": 4,
    "deterministic": True,                   # True → adds "--deterministic"
}

# Arguments you want to sweep over (each key is a list of values)
VARIABLE_PARAMS = {
    "dataset_name": ["REALDISP"],
    "body_position": ["right_wrist"],
    "body_position_1":["right_wrist"],
    "probability": [1.0],
    "cv_fold": [0, 1, 2, 3, 4, 5],
    "samples_per_class":[10,20,40,80,1000000],
    "max_angle_augmentation": [180.0],
    "rotation_view": [4],
    # you can also sweep others, e.g.:
    # "batch_size": [32, 64],
    # "learning_rate": [1e-3, 5e-4],
    "seed": [42, 43, 44, 45, 46],
}

# ---------------------------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------------------------

def format_arg(name, value):
    """
    Format a single CLI argument.
    - Booleans: True  → "--name"
                False → (omit)
    - Others:   "--name value"
    """
    if isinstance(value, bool):
        return f"--{name}" if value else ""
    return f"--{name} {shlex.quote(str(value))}"


# ---------------------------------------------------------------------------
# MAIN: GENERATE COMMANDS
# ---------------------------------------------------------------------------

def main():
    # Ensure stable ordering of parameters
    fixed_keys = sorted(FIXED_PARAMS.keys())
    var_keys = sorted(VARIABLE_PARAMS.keys())

    # Build cartesian product of all variable parameters
    var_values_product = itertools.product(
        *[VARIABLE_PARAMS[k] for k in var_keys]
    )

    cmd_index = 0

    for combo in var_values_product:
        # Build a dict of current variable settings
        current_vars = dict(zip(var_keys, combo))

        # Collect all arguments (fixed + current vars)
        args = []

        # Fixed first
        for k in fixed_keys:
            v = FIXED_PARAMS[k]
            arg = format_arg(k, v)
            if arg:
                args.append(arg)

        # Then variable
        for k in var_keys:
            v = current_vars[k]
            arg = format_arg(k, v)
            if arg:
                args.append(arg)

        # Assemble full command
        cmd = f"python {MAIN_SCRIPT} " + " ".join(args) + " &"
        print(cmd)

        cmd_index += 1
        # Every MAX_PARALLEL commands, print a "wait"
        if cmd_index % MAX_PARALLEL == 0:
            print("wait")

    # Final wait if the last batch was incomplete
    if cmd_index % MAX_PARALLEL != 0:
        print("wait")


if __name__ == "__main__":
    main()
