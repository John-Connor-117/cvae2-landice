format:
	uv run ruff format

lint:
	uv run ruff check --fix

validate: format lint

test:
	uv run pytest -q

# Convert Salma's .pt checkpoints (pickles) to the portable safetensors + JSON pairs the module reads.
convert src dst:
	uv run --group convert python tools/convert_checkpoints.py {{src}} {{dst}}

# Build the module input-data archive (FACTS2 input-data guidelines 4-6): no wrapping folder, no junk.
archive models_root:
	cd {{models_root}} && COPYFILE_DISABLE=1 tar --exclude='.DS_Store' --exclude='._*' -czf ../cvae2_landice_project_data.tgz models
