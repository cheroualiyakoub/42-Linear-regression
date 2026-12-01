NAME        = linear_regression

PYTHON      = python3
VENV        = venv
VENV_PY     = $(VENV)/bin/python
VENV_PIP    = $(VENV)/bin/pip

TRAIN       = train.py
PREDICT     = predict.py
THETAS      = thetas.txt

all: install

install: $(VENV)/.installed

$(VENV)/.installed: requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install -r requirements.txt
	touch $(VENV)/.installed

train: install
	$(VENV_PY) $(TRAIN)

predict: install
	$(VENV_PY) $(PREDICT)

clean:
	rm -f $(THETAS) *.png
	rm -rf __pycache__

fclean: clean
	rm -rf $(VENV)

re: fclean all

.PHONY: all install train predict clean fclean re