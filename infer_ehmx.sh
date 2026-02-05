#!/bin/bash

# Run with black background (bg_color=0.0)
python infer_ehmx.py --output_root /home/szj/EHM-X/outputs/lhm-black --bg_color 0.0

# Run with white background (bg_color=1.0)
python infer_ehmx.py --output_root /home/szj/EHM-X/outputs/lhm-white --bg_color 1.0
