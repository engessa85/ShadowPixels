from pathlib import Path
from datetime import datetime,timezone
from uuid import uuid4
import json,platform

def new_experiment(root,kind,metadata):
    folder=Path(root)/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'metadata.json').write_text(json.dumps(dict(kind=kind,python=platform.python_version(),settings=metadata),indent=2),encoding='utf-8')
    return folder
