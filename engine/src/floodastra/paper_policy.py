"""Fail-closed, source-backed configuration contract for the v1.8 paper cases.

This validates declared configuration and input provenance. It neither supplies
missing physical parameters nor establishes observation skill or user approval.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


class PaperPolicyError(ValueError):
    """A paper configuration is missing required evidence or is inconsistent."""


# Stable IDs match Claude's canonical feature manifest, sections A-F.
# Human-readable labels are metadata; they must not silently rename audit keys.
FEATURE_ITEMS = {
    'A1': 'rainfall', 'A2': 'receiving_water', 'A3': 'initial_water',
    'A4': 'antecedent_moisture', 'B1': 'terrain_mesh',
    'B2': 'impervious_fraction', 'B3': 'buildings', 'B4': 'land_cover_roughness', 'C1': 'infiltration',
    'C2': 'soil_saturation_recovery', 'C3': 'canopy_interception', 'D1': 'channels_creeks',
    'D2': 'storm_drains', 'D3': 'roads', 'D4': 'culverts',
    'D5': 'flap_gates', 'D6': 'pumps', 'E1': 'designated_storage',
    'E2': 'building_exposure', 'E3': 'population_exposure',
    'F1': 'validation_observations', 'F2': 'road_conditioned_baseline',
}
FEATURES = tuple(FEATURE_ITEMS)
REPRESENTATIONS = {'resolved_geometry', 'subgrid_parameterization', 'exposure_only',
                   'direct_input', 'absent', 'not_applicable', 'excluded'}
# Canonical table status -> executable representation. RES also covers direct
# observed forcing; SUB must never be promoted to resolved geometric truth.
MANIFEST_REPRESENTATIONS = {
    'RES': {'resolved_geometry','direct_input'}, 'SUB': {'subgrid_parameterization'},
    'EXP': {'exposure_only'}, 'ABS': {'absent'}, 'N/A': {'not_applicable'}, 'EXCL': {'excluded'},
}
CITY_GROUPS = {name:'Screen' for name in ('ahmedabad','bangalore','bangkok','dhaka',
              'dar_es_salaam','porto_alegre','manila','dubai')}
CITY_GROUPS.update(surat='Surat',gurugram='Gurugram',houston='Houston',
                   rotterdam='Rotterdam',jakarta='Jakarta')
MANDATORY_FEATURES = {'A1','A2','A3','A4','B1','B2','B4','C1','C2'}


def manifest_city_rows(text: str, city: str) -> dict[str,str]:
    """Read only stable feature tables A-F; section H decisions never qualify."""
    _require(city in CITY_GROUPS, f'No canonical city group for {city}.')
    group=CITY_GROUPS[city]
    header=None;rows={}
    for line in text.splitlines():
        if re.match(r'^## [G-Z]\.',line):break
        if not line.startswith('|'):continue
        cells=[value.strip() for value in line.strip().strip('|').split('|')]
        if len(cells)>2 and cells[0]=='#' and cells[1]=='Item':
            header=cells;continue
        if not cells or cells[0] not in FEATURES:continue
        _require(header is not None and group in header and len(cells)==len(header),
                 f'Canonical manifest has malformed feature row {cells[0]}.')
        _require(cells[0] not in rows,f'Duplicate canonical feature row {cells[0]}.')
        rows[cells[0]]=cells[header.index(group)]
    _require(set(rows)==set(FEATURES),'Canonical manifest lacks the exact A1-F2 feature rows.')
    return rows


SOIL_SOURCES = {'local_measured', 'local_calibrated', 'national_map', 'global_map', 'literature_prior'}
_SHA = re.compile(r'^[0-9a-f]{64}$')


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PaperPolicyError(message)


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def baseline_digest(policy: dict) -> str:
    """Fingerprint the declared common baseline, independent of project arm/name.

    A project arm may apply a separately recorded intervention delta; it cannot
    silently change the common terrain/soil/forcing or input-data baseline.
    """
    return _digest({key: policy[key] for key in ('city', 'engine_family', 'canonical_manifest_source_id', 'baseline', 'forcing', 'infiltration',
                                                'soil', 'initial_moisture', 'drainage',
                                                'surface_accounting', 'features', 'datasets')})


def validate_paper_policy(policy: dict, *, city: str, root: Path,
                          expected_formulation: str | None = None,
                          expected_engine_family: str | None = None) -> dict:
    """Validate one manifest and hash every declared clipped input file.

    ``expected_formulation`` must be supplied by the consuming adapter so that a
    declared law cannot be accepted while an incompatible operator is running.
    Input paths are relative to the manifest, or explicit absolute source paths.
    """
    _require(isinstance(policy, dict), 'Paper policy must be a JSON object.')
    _require(policy.get('schema_version') == 1, 'Unsupported paper-policy schema_version.')
    _require(policy.get('status') == 'frozen', 'Paper policy is not frozen; full paper runs are held.')
    _require(_text(policy.get('policy_id')), 'Missing policy_id.')
    _require(expected_engine_family is not None and policy.get('engine_family') == expected_engine_family,
             'Adapter must supply the actual engine family; declared engine family must match it.')
    _require(policy.get('city') == city, 'Paper policy belongs to another city.')
    for key in ('baseline', 'forcing', 'infiltration', 'soil', 'initial_moisture',
                'drainage', 'surface_accounting', 'features'):
        _require(isinstance(policy.get(key), dict), f'Missing {key} configuration.')
    baseline = policy['baseline']
    for key in ('terrain_sha256', 'mesh_sha256'):
        _require(bool(_SHA.fullmatch(str(baseline.get(key, '')))), f'Missing valid baseline.{key}.')
    infiltration = policy['infiltration']
    _require(infiltration.get('enabled') is True, 'Infiltration must be enabled for paper runs.')
    _require(infiltration.get('application') == 'surface_operator',
             'Paper adapter requires exactly one surface infiltration operator.')
    _require(_text(infiltration.get('formulation')), 'Missing infiltration formulation.')
    _require(expected_formulation is not None, 'Adapter must declare its actual infiltration formulation.')
    _require(infiltration['formulation'] == expected_formulation,
             'Declared infiltration law does not match the adapter operator.')
    forcing = policy['forcing']
    _require(forcing.get('kind') in ('observed_event', 'design_storm'), 'Unknown forcing kind.')
    _require(forcing.get('rainfall') == 'gross' and forcing.get('losses_preapplied') is False,
             'Use gross rainfall; pre-applied losses would double-count infiltration.')
    _require(_text(forcing.get('source_id')), 'Missing rainfall source_id.')
    soil = policy['soil']
    _require(soil.get('source_class') in SOIL_SOURCES, 'Unknown soil source_class.')
    for key in ('parameter_mapping', 'storage_reference', 'source_id'):
        _require(_text(soil.get(key)), f'Missing soil.{key}.')
    if soil['source_class'] == 'literature_prior':
        _require(_text(soil.get('fallback_justification')),
                 'Literature soil priors require an explicit data-gap justification.')
    moisture = policy['initial_moisture']
    _require(moisture.get('storage_reference') == soil['storage_reference'],
             'Initial soil water and capacity use different storage references.')
    _require(moisture.get('mode') in ('measured', 'reanalysis', 'prescribed_scenario'),
             'Unknown initial-moisture mode.')
    _require(_text(moisture.get('source_id')), 'Missing initial-moisture source/scenario evidence.')
    if forcing['kind'] == 'observed_event':
        _require(moisture['mode'] in ('measured', 'reanalysis'),
                 'Observed events require evidence-based antecedent moisture.')
    else:
        _require(_text(moisture.get('scenario_name')), 'Design-storm soil state needs a named scenario.')
    drainage = policy['drainage']
    _require(drainage.get('mode') in ('closed', 'draining'), 'Unknown soil lower-boundary mode.')
    _require(_text(drainage.get('lower_boundary_evidence')), 'Missing soil lower-boundary evidence.')
    if drainage['mode'] == 'draining':
        _require(drainage.get('threshold') == 'field_capacity',
                 'Soil drainage must declare its field-capacity threshold.')
        _require(drainage.get('separate_cumulative_flux_ledger') is True,
                 'Deep percolation needs a separate cumulative flux ledger.')
    accounting = policy['surface_accounting']
    _require(accounting.get('infiltration_area') == 'pervious_area',
             'Infiltration must be applied over pervious area only.')
    _require(accounting.get('water_channel_infiltration') == 'zero',
             'Water/channel infiltration must be explicitly excluded.')
    _require(accounting.get('roof_runoff') in ('plan_rain_over_open_storage', 'conservative_redistribution'),
             'Missing mass-conserving roof-rainfall accounting.')
    _require(accounting.get('pervious_area_scaled_once') is True,
             'Pervious area must be accounted for exactly once.')
    _require(_text(accounting.get('impervious_source_id')), 'Missing impervious-area source.')
    datasets = policy.get('datasets')
    _require(isinstance(datasets, list) and bool(datasets), 'No source datasets declared.')
    sources: dict[str, dict] = {}
    verified = []
    source_paths = {}
    for layer in datasets:
        _require(isinstance(layer, dict), 'Invalid dataset record.')
        identity = layer.get('id')
        _require(_text(identity) and identity not in sources, 'Missing or duplicate dataset id.')
        for key in ('path', 'units', 'crs', 'coverage_rule', 'missing_value_rule'):
            _require(_text(layer.get(key)), f'Dataset {identity} lacks {key}.')
        resolution = layer.get('native_resolution_m')
        nonspatial = resolution is None and layer.get('spatial_support') in (
            'point_observation', 'time_series', 'scenario_definition')
        _require(nonspatial or (isinstance(resolution, (int, float)) and not isinstance(resolution, bool)
                 and math.isfinite(resolution) and resolution > 0),
                 f'Dataset {identity} needs its native resolution, not a resampled label.')
        _require(bool(_SHA.fullmatch(str(layer.get('sha256', '')))), f'Dataset {identity} lacks SHA256.')
        filename = Path(layer['path'])
        if not filename.is_absolute():
            filename = root / filename
        _require(filename.is_file(), f'Dataset {identity} is unavailable: {filename}')
        with filename.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        _require(digest == layer['sha256'], f'Dataset {identity} hash differs from the frozen policy.')
        sources[identity] = layer
        source_paths[identity] = filename
        verified.append({'id': identity, 'sha256': digest, 'bytes': filename.stat().st_size})
    required_sources = [forcing['source_id'], soil['source_id'], moisture['source_id'],
                        accounting['impervious_source_id'], infiltration.get('parameter_source_id')]
    if drainage['mode'] == 'draining':
        required_sources.append(drainage.get('source_id'))
    for identity in required_sources:
        _require(_text(identity) and identity in sources,
                 f'Referenced source {identity!r} has no verified dataset record.')
    _require(set(policy['features']) == set(FEATURES),
             'Feature audit must use exactly the stable manifest IDs A1-F2; missing or unknown IDs.')
    manifest_id=policy.get('canonical_manifest_source_id')
    _require(manifest_id in sources,'Missing verified canonical feature-manifest source.')
    blob=source_paths[manifest_id].read_bytes()
    _require(hashlib.sha256(blob).hexdigest()==sources[manifest_id]['sha256'],
             'Canonical manifest changed during preflight.')
    canonical=manifest_city_rows(blob.decode(),city)
    for name in FEATURES:
        feature = policy['features'].get(name)
        _require(isinstance(feature, dict), f'Feature {name} has not been audited.')
        representation = feature.get('representation')
        _require(representation not in ('TODO','todo'),f'TODO feature {name} blocks paper runs.')
        if name in MANDATORY_FEATURES:
            _require(representation in ('resolved_geometry','subgrid_parameterization','direct_input'),
                     f'Mandatory physical feature {name} cannot be absent or not applicable.')
        _require(representation in REPRESENTATIONS, f'Unknown representation for {name}.')
        _require(feature.get('data_status') in ('available', 'unavailable', 'not_applicable'),
                 f'Feature {name} has unknown data availability.')
        if representation in ('resolved_geometry', 'subgrid_parameterization', 'exposure_only', 'direct_input'):
            _require(feature['data_status'] == 'available', f'Feature {name} representation contradicts availability.')
            _require(feature.get('source_id') in sources, f'Feature {name} lacks its source.')
        if representation == 'not_applicable':
            _require(feature['data_status'] == 'not_applicable', f'Feature {name} applicability is inconsistent.')
        if representation in ('absent', 'exposure_only', 'not_applicable', 'excluded'):
            _require(_text(feature.get('reason')), f'Feature {name} needs a declared limitation/reason.')
        if representation == 'excluded':
            _require(_text(feature.get('decision_reference')), f'Feature {name} exclusion needs its decision reference.')
        if feature['data_status'] == 'available' and representation in ('absent', 'exposure_only'):
            _require(_text(feature.get('hydraulic_exclusion_rationale')),
                     f'Available {name} data is not used hydraulically; explain the exclusion.')
        match=re.match(r'^(RES|SUB|EXP|ABS|N/A|EXCL|TODO)\b',canonical[name])
        _require(match is not None,f'Canonical manifest {name} needs an explicit status code.')
        status=match.group(1)
        _require(status!='TODO',f'Canonical TODO feature {name} blocks paper runs.')
        _require(representation in MANIFEST_REPRESENTATIONS[status],
                 f'Feature {name} contradicts canonical manifest status {status}.')
        if status=='EXCL':
            _require(feature['decision_reference']==canonical[name],
                     f'Feature {name} exclusion decision must match the verified canonical manifest.')
    cross_sources={'A1':forcing['source_id'],'A4':moisture['source_id'],
                   'B2':accounting['impervious_source_id'],'C1':infiltration['parameter_source_id']}
    for identity,source in cross_sources.items():
        _require(policy['features'][identity].get('source_id')==source,
                 f'Feature {identity} source contradicts its physical configuration.')
    c2=policy['features']['C2']
    _require(c2.get('formulation')==expected_formulation and c2.get('lower_boundary')==drainage['mode'],
             'Feature C2 contradicts the actual soil law or lower boundary.')
    _require(policy['features']['A4'].get('moisture_mode')==moisture['mode'],
             'Feature A4 contradicts the initial-moisture mode.')
    return {'policy_id': policy['policy_id'], 'policy_sha256': _digest(policy),
            'baseline_sha256': baseline_digest(policy), 'city': city,
            'formulation': expected_formulation, 'canonical_manifest_sha256':sources[manifest_id]['sha256'],
            'canonical_city_rows':canonical, 'verified_datasets': verified,
            'paper_configuration_preflight': 'PASS', 'observation_validation': 'NOT_ESTABLISHED_BY_PREFLIGHT'}


def load_paper_policy(path: Path, *, city: str, expected_formulation: str, expected_engine_family: str) -> dict:
    try:
        policy = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise PaperPolicyError(f'Cannot read paper policy {path}: {exc}') from exc
    return validate_paper_policy(policy, city=city, root=path.parent,
                                 expected_formulation=expected_formulation,expected_engine_family=expected_engine_family)
