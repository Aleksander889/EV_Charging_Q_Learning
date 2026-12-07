python -m unittest discover -v
python -m mappenavn.filnavn
mypy --strict --pretty .
source .venv/Scripts/activate
source .venv_wsl/bin/activate
python -m venv .venv
python -m pip install -r requirements.txt
python -m pytest <filstil> -v
