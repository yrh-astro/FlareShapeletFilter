from config import CFG

DERIVED = {'SHAPELET_GROUPS', 'SHAPELET_LENGTH', 'GAP_SCALE'}
REQUIRED = [k for k in dir(CFG) if k.isupper() and not k.startswith('_') and k not in DERIVED]


def require_user_config():
    missing = [k for k in REQUIRED if getattr(CFG, k) is None]
    if missing:
        raise RuntimeError('unset CFG fields: ' + ', '.join(missing))
    return True
