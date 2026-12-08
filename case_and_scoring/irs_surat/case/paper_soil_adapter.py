"""Bind native-mesh prepared soil to the actual Surat operator, before GPU ordering."""
from pathlib import Path
from dataclasses import fields,replace
import json,hashlib
import numpy as np
from floodastra.paper_adapter import (RAW_FIELDS,arrays_digest,prepare_paper_case,soil_builder_digest,source_tree_digest)
from floodastra.physics.soil_parameters import prepare_soil
from floodastra.physics.soil_storage import SoilStorageOptions


def mapped_soil(case,args,*,engine_identity,case_identity,engine_src,case_src,forcing_path):
    raw_path=Path(args.soil_parameters);surface_path=Path(args.surface_parameters)
    with np.load(surface_path,allow_pickle=False) as surf:
        water=surf['water_mask'].astype(bool);pervious=surf['pervious_fraction'].copy()
    phi=np.ones(len(case.h0)) if case.topology_host.storage_porosity is None else np.asarray(case.topology_host.storage_porosity)
    active=np.ones(len(case.h0),bool) if case.topology_host.active_mask is None else np.asarray(case.topology_host.active_mask)>.5
    with np.load(raw_path,allow_pickle=False) as raw:
        if str(raw['mesh_sha256'])!=arrays_digest(np.asarray(case.nodes_xy,dtype='<f8'),np.asarray(case.triangles,dtype='<i8')):
            raise ValueError('Mapped soil does not match the native mesh.')
        if str(raw['terrain_sha256'])!=arrays_digest(np.asarray(case.topology_host.bed_elevation_m,dtype='<f4')):
            raise ValueError('Mapped soil does not match the native terrain.')
        if str(raw['parameter_area_basis'])!='pervious_soil':raise ValueError('Soil was already area scaled.')
        values={k:raw[k].copy() for k in RAW_FIELDS}
        if not np.array_equal(values['pervious_fraction'],pervious):raise ValueError('Soil and surface sealed-share fields disagree.')
    prepared=prepare_soil(**values,storage_porosity=phi,water_mask=water,active_mask=active)
    receipt={'paper_configuration_preflight':'DIAGNOSTIC_NOT_FROZEN','soil_preparation':prepared.receipt,
             'raw_soil_sha256':hashlib.sha256(raw_path.read_bytes()).hexdigest(),
             'surface_parameters_sha256':hashlib.sha256(surface_path.read_bytes()).hexdigest()}
    if args.paper_policy:
        path=Path(args.paper_policy);policy=json.loads(path.read_text())
        actual={key:getattr(args,key) for key in ('scenario','event','hours','cfl','max_dt','order','stage_bc','exchange','hotstart_q','advection','roughness','warm_start','snapshot_seconds')}
        if policy.get('case_settings')!=actual:raise ValueError('Case settings differ from the frozen paper configuration.')
        def declared(identity):
            layer=next(x for x in policy['datasets'] if x['id']==identity)
            p=Path(layer['path']);return (p if p.is_absolute() else path.parent/p).resolve()
        if declared(policy['infiltration']['parameter_source_id'])!=raw_path.resolve():raise ValueError('Actual mapped soil is not the declared policy source.')
        if declared(policy['surface_accounting']['impervious_source_id'])!=surface_path.resolve():raise ValueError('Actual surface parameters are not the policy source.')
        runtime={'engine_commit':engine_identity,'engine_sources_sha256':source_tree_digest(engine_src),
          'case_commit':case_identity,'case_sources_sha256':source_tree_digest(case_src),'soil_builder_sha256':soil_builder_digest(),
          'physical_dtype':'float32','snapshot_interval_s':float(args.snapshot_seconds),'horizon_s':float(args.hours)*3600,
          'observer_enabled':False,'scoring_contract':'bc3b89e'}
        result=prepare_paper_case(path,city='surat',nodes_xy=case.nodes_xy,triangles=case.triangles,
            bed_elevation_m=case.topology_host.bed_elevation_m,storage_porosity=phi,water_mask=water,active_mask=active,
            forcing_path=forcing_path,engine_family='1.8',runtime_contract=runtime)
        prepared,receipt=result.soil,result.receipt
    return {'infiltration':prepared.infiltration,'soil_storage_options':SoilStorageOptions(prepared.field_capacity_m,prepared.drainage_rate_mps)},receipt


def reorder_soil_keywords(keywords,new_to_old):
    """Pure permutation after the sole native-area conversion; never rescale again."""
    out=dict(keywords)
    for key in ('infiltration','soil_storage_options'):
        value=out.get(key)
        if value is None:continue
        changes={}
        for f in fields(value):
            a=np.asarray(getattr(value,f.name))
            if a.ndim:
                if a.shape!=(len(new_to_old),):raise ValueError('Soil runtime field is not cell aligned.')
                changes[f.name]=a[new_to_old]
        out[key]=replace(value,**changes)
    return out
