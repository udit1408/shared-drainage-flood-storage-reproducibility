"""Shared fail-closed case adapter: verified raw soil -> one prepared soil law.

Callers provide their actual geometry, forcing path and source/runtime pins.
Nothing here fills missing maps or freezes a draft configuration automatically.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from floodastra.paper_policy import PaperPolicyError,validate_paper_policy
from floodastra.physics.soil_parameters import PreparedSoil,prepare_soil

RAW_FIELDS=('theta_s','theta_fc','theta_wp','theta_i','depth_m','ksat_mps',
            'drainage_ksat_mps','decay_per_s','pervious_fraction','lower_boundary_closed','f0_to_ksat')
RUNTIME_KEYS={'engine_commit','engine_sources_sha256','case_commit','case_sources_sha256',
              'soil_builder_sha256','physical_dtype','snapshot_interval_s','horizon_s',
              'observer_enabled','scoring_contract'}


def arrays_digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        a=np.ascontiguousarray(a)
        h.update(a.dtype.str.encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def source_tree_digest(path):
    path=Path(path);h=hashlib.sha256()
    for p in sorted(path.rglob('*.py')):
        if '__pycache__' in p.parts:continue
        h.update(str(p.relative_to(path)).encode());h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def soil_builder_digest():
    from floodastra.physics import soil_parameters
    return hashlib.sha256(Path(__file__).read_bytes()+Path(soil_parameters.__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class PreparedPaperCase:
    soil: PreparedSoil
    receipt: dict


def prepare_paper_case(path,*,city,nodes_xy,triangles,bed_elevation_m,storage_porosity,
                       water_mask,active_mask,forcing_path,engine_family,runtime_contract):
    """Reject source/mesh/forcing/runtime disagreement before allocating GPU state."""
    path=Path(path)
    try:policy=json.loads(path.read_text())
    except (OSError,ValueError) as exc:raise PaperPolicyError(f'Cannot read paper configuration: {exc}') from exc
    def require(ok,message):
        if not ok:raise PaperPolicyError(message)
    require(policy.get('status')=='frozen','Paper configuration is not frozen.')
    require(set(runtime_contract)==RUNTIME_KEYS,'Adapter runtime evidence lacks the required pins/settings.')
    require(runtime_contract['physical_dtype']=='float32' and runtime_contract['observer_enabled'] is False,
            'Paper runtime must use plain float32 with observer off.')
    require(runtime_contract['snapshot_interval_s']==900.,'Paper outputs require the common 15-minute cadence.')
    require(runtime_contract['scoring_contract']=='bc3b89e','Paper scoring tolerances are not the frozen contract.')
    require(runtime_contract['soil_builder_sha256']==soil_builder_digest(),'Soil builder differs from runtime evidence.')
    baseline=policy.get('baseline',{})
    require(baseline.get('runtime')==runtime_contract,'Actual source pins or runtime settings differ from frozen policy.')
    mesh_sha=arrays_digest(np.asarray(nodes_xy,dtype='<f8'),np.asarray(triangles,dtype='<i8'))
    terrain_sha=arrays_digest(np.asarray(bed_elevation_m,dtype='<f4'))
    require(baseline.get('mesh_sha256')==mesh_sha,'Actual mesh differs from frozen paper policy.')
    require(baseline.get('terrain_sha256')==terrain_sha,'Actual terrain differs from frozen paper policy.')
    sources={r['id']:r for r in policy.get('datasets',[])}
    def source(identity):
        require(identity in sources,f'Missing source record {identity!r}.')
        layer=sources[identity];p=Path(layer['path'])
        p=p if p.is_absolute() else path.parent/p
        require(p.is_file(),f'Paper source unavailable: {p}')
        with p.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        require(digest==layer.get('sha256'),f'Paper source hash changed: {p}')
        return p
    actual_forcing=source(policy.get('forcing',{}).get('source_id'))
    require(actual_forcing.resolve()==Path(forcing_path).resolve(),'Declared rainfall source is not the adapter forcing file.')
    parameters=source(policy.get('infiltration',{}).get('parameter_source_id'))
    with np.load(parameters,allow_pickle=False) as raw:
        required=set(RAW_FIELDS)|{'mesh_sha256','terrain_sha256','parameter_area_basis'}
        require(set(raw.files)==required,'Raw soil bundle fields are missing/unknown; no implicit defaults or duplicate scaling.')
        require(str(raw['mesh_sha256'])==mesh_sha and str(raw['terrain_sha256'])==terrain_sha,
                'Raw soil bundle belongs to another mesh/terrain.')
        require(str(raw['parameter_area_basis'])=='pervious_soil','Soil bundle was already scaled or lacks its area basis.')
        n=len(triangles)
        values={key:raw[key].copy() for key in RAW_FIELDS}
        require(all(a.ndim==0 or a.shape==(n,) for a in values.values()),'Soil bundle is not aligned to solver cells.')
    prepared=prepare_soil(**values,storage_porosity=storage_porosity,water_mask=water_mask,active_mask=active_mask)
    formulation='storage_horton_v1' if np.any(prepared.drainage_rate_mps>0.) else 'finite_storage_horton_reference'
    receipt=validate_paper_policy(policy,city=city,root=path.parent,
                                  expected_formulation=formulation,expected_engine_family=engine_family)
    receipt['runtime']=runtime_contract
    receipt['soil_preparation']=prepared.receipt
    return PreparedPaperCase(prepared,receipt)
