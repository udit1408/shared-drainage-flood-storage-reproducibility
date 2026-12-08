"""Verified mapped-soil case adapter; all data and runtime pins fail closed."""
from pathlib import Path
import os,subprocess
import numpy as np
from floodastra.paper_adapter import prepare_paper_case,source_tree_digest,soil_builder_digest

ENGINE=Path(os.environ.get('FLOODASTRA_SRC','$HOME/Documents/FloodAstraPlus-codex-soil-roundoff/src')).resolve().parent
CASE=Path(__file__).resolve().parent

def runtime_contract(hours):
    return dict(engine_commit=((ENGINE/'ENGINE_COMMIT').read_text().strip() if (ENGINE/'ENGINE_COMMIT').is_file() else subprocess.check_output(['git','-C',str(ENGINE),'rev-parse','HEAD'],text=True).strip()),
        engine_sources_sha256=source_tree_digest(ENGINE/'src'),
        case_commit=subprocess.check_output(['git','-C',str(CASE),'rev-parse','HEAD'],text=True).strip(),
        case_sources_sha256=source_tree_digest(CASE),soil_builder_sha256=soil_builder_digest(),
        physical_dtype='float32',snapshot_interval_s=900.,horizon_s=hours*3600.,observer_enabled=False,scoring_contract='bc3b89e')

def prepare(case,event,policy_path,hours,args):
    import json
    policy_path=Path(policy_path);policy=json.loads(policy_path.read_text())
    assert policy['case_settings']=={k:getattr(args,k) for k in policy['case_settings']},'Actual case settings disagree with policy'
    root=policy_path.parent
    with np.load(root/'impervious.npz') as f:water=f['water_mask']
    result=prepare_paper_case(policy_path,city='gurugram',nodes_xy=case.nodes_xy,triangles=case.triangles,
        bed_elevation_m=case.topology_host.bed_elevation_m,storage_porosity=case.topology_host.storage_porosity,
        water_mask=water,active_mask=case.topology_host.active_mask,
        forcing_path=CASE.parent/'inputs/rain'/f'hyetograph_{event}.csv',engine_family='1.8',runtime_contract=runtime_contract(hours))
    from forcing_checks import check_forcing
    result.receipt['forcing_checklist']=check_forcing(case,event,policy,policy_path)
    case.infiltration=result.soil.infiltration
    case.paper_prepared_soil=result.soil
    case.meta['infiltration']={'rule':'Mapped storage-driven Horton; exact pervious/porosity conversion once','calibrated':False,'preflight':result.receipt}
    return result.receipt
