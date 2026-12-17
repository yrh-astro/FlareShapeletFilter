from pathlib import Path

REQUIRED = ('project_id', 'user_acknowledgement')

def require_user_config():
    root = Path(__file__).resolve().parents[2]
    path = root / 'configs' / 'params.yaml'
    if not path.exists():
        raise RuntimeError
    text = path.read_text()
    values = {}
    for line in text.splitlines():
        if ':' not in line:
            continue
        key, value = line.split(':', 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    for key in REQUIRED:
        if not values.get(key) or values[key] in ('null', 'None', '""', "''"):
            raise RuntimeError
