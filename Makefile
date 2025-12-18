.PHONY: build
build:
	sphinx-build -b html docs/source/ docs/build/html
	python -m build
	twine check dist/*

.PHONY: buildt
buildt:
	poetry install

.PHONY: clean
clean:
	rm -rf docs/build/html
	rm -rf dist
	rm -rf src/pjigrad.egg-info
	rm -rf src/pjigrad/__pycache__
	rm -rf src/pjigrad/*.pyc
	rm -rf examples/__pycache__
	rm -rf tests/__pycache__
	rm -f *.log

.PHONY: docs
docs:
	sphinx-build -b html docs/source/ docs/build/html

.PHONY: pre
pre:
	poetry export -f requirements.txt --output requirements.txt --without-hashes
	tox
	# python -m pytest --doctest-modules src --capture=fd
	python precommit.py
	git status

.PHONY: test
test:
	python -m pytest --capture=fd
	python -m pytest --doctest-modules src --capture=fd

.PHONY: testv
testv:
	python -m pytest -vv --capture=fd
