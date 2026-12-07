NAME        = linear_regression

PYTHON      = python3
VENV        = venv
VENV_PY     = $(VENV)/bin/python
VENV_PIP    = $(VENV)/bin/pip

TRAIN       = train.py
PREDICT     = predict.py
PRECISION   = precision.py
ANALYSIS    = analysis.ipynb
THETAS      = thetas.txt
PLOT        = regression.png

all: train

# train needs matplotlib to save the picture, so it runs in the venv
train: install
	$(VENV_PY) $(TRAIN)

# predict and precision only use the Python standard library: no install needed
predict:
	$(PYTHON) $(PREDICT)

precision:
	$(PYTHON) $(PRECISION)

install: $(VENV)/.installed

$(VENV)/.installed: requirements.txt
	@command -v $(PYTHON) > /dev/null || { echo "python3 not found: sudo apt install python3 python3-venv"; exit 1; }
	$(PYTHON) -m venv $(VENV) || { echo "venv failed: sudo apt install python3-venv"; exit 1; }
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install -r requirements.txt
	touch $(VENV)/.installed

analysis: install
	$(VENV_PY) -m jupyter notebook $(ANALYSIS)

clean:
	rm -f $(THETAS) $(PLOT)
	rm -rf __pycache__

fclean: clean
	rm -rf $(VENV)

re: fclean all

.PHONY: all train predict precision install analysis clean fclean re
