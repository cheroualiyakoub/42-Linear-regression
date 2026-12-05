NAME        = linear_regression

PYTHON      = python3
VENV        = venv
VENV_PY     = $(VENV)/bin/python
VENV_PIP    = $(VENV)/bin/pip

TRAIN       = train.py
PREDICT     = predict.py
ANALYSIS    = analysis.ipynb
THETAS      = thetas.txt

all: train

# train.py and predict.py only use the Python standard library: no install needed
train:
	$(PYTHON) $(TRAIN)

predict:
	$(PYTHON) $(PREDICT)

# the venv is only needed for the notebook (pandas, matplotlib, jupyter)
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
	rm -f $(THETAS)
	rm -rf __pycache__

fclean: clean
	rm -rf $(VENV)

re: fclean all

.PHONY: all train predict install analysis clean fclean re
