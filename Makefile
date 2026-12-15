# Common commands. Run from the repo root with the virtual environment active.
# On macOS the interactive viewer needs mjpython (comes with the mujoco package).

PY    ?= python
MJPY  ?= mjpython

.PHONY: help install test demo demo-layer1 demo-jacobian scan dashboard model \
        train-layer1 train-layer2 eval-layer1 eval-layer2 videos clean

help:            ## list the commands
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-14s %s\n", $$1, $$2}'

install:         ## install the package (editable) with test tools
	$(PY) -m pip install -e ".[dev]"

test:            ## run the test suite
	$(PY) -m pytest -q

demo:            ## live viewer: desk scene, mood policy (F8 sleep, F9 wake, F10 scan, Enter pause)
	$(MJPY) scripts/demo/view_live.py --scene desk --policy models/layer2_moods

demo-layer1:     ## live viewer: the Layer 1 gaze policy on a moving target
	$(MJPY) scripts/demo/view_live.py --policy models/layer1_gaze --moving

demo-jacobian:   ## live viewer: the Jacobian baseline on a moving target, to compare
	$(MJPY) scripts/demo/view_live.py --jacobian --moving

scan:            ## headless 360 deg scan of the desk scene -> results/scans/
	$(PY) scripts/demo/run_scan.py

dashboard:       ## all head sensors in one window
	$(PY) scripts/demo/sensor_dashboard.py

model:           ## regenerate assets/mjcf/jerry.xml from scripts/tools/gen_model.py
	$(PY) scripts/tools/gen_model.py

train-layer1:    ## train the Layer 1 gaze policy -> runs/
	$(PY) scripts/train/train.py --config configs/layer1_gaze.yaml

train-layer2:    ## train the Layer 2 mood policy -> runs/
	$(PY) scripts/train/train.py --config configs/layer2_moods.yaml

eval-layer1:     ## Jacobian baseline vs Layer 1 policy -> results/layer1/eval.md
	$(PY) scripts/eval/evaluate_gaze.py --run models/layer1_gaze

eval-layer2:     ## every mood vs the Layer 1 policy -> results/layer2/eval.md
	$(PY) scripts/eval/evaluate_moods.py --run models/layer2_moods --reference models/layer1_gaze

videos:          ## re-record the demo videos -> results/videos/
	$(PY) scripts/record/record_gaze.py --run models/layer1_gaze
	$(PY) scripts/record/record_moods.py --run models/layer2_moods
	$(PY) scripts/record/record_sleep_demo.py --run models/layer2_moods
	$(PY) scripts/demo/run_scan.py --video results/videos/scan_demo.mp4

clean:           ## remove caches (keeps runs/ and results/)
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache src/*.egg-info
