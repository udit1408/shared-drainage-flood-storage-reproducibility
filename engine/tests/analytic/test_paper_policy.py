"""The paper gate must reject scientifically inconsistent or changed inputs."""
from copy import deepcopy
import hashlib

import pytest

from floodastra.paper_policy import FEATURES, PaperPolicyError, baseline_digest, validate_paper_policy


@pytest.fixture
def policy(tmp_path):
    layers=[]
    for identity in ('rain','soil','moisture','impervious','parameters'):
        p=tmp_path/(identity+'.data');p.write_bytes(identity.encode())
        layers.append({'id':identity,'path':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                       'units':'SI documented in parameter recipe','crs':'EPSG:32640',
                       'native_resolution_m':250.,'coverage_rule':'all active cells',
                       'missing_value_rule':'fail; no silent fill'})
    features={name:{'representation':'direct_input','data_status':'available','source_id':'soil'} for name in FEATURES}
    for name,source in {'A1':'rain','A4':'moisture','B2':'impervious','C1':'parameters'}.items():
        features[name]['source_id']=source
    features['A4']['moisture_mode']='reanalysis'
    features['C2'].update(formulation='storage_horton_v1',lower_boundary='closed')
    manifest=tmp_path/'features.md'
    manifest.write_text('| # | Item | Surat |\n|---|---|---|\n'+''.join(f'| {key} | fixture | RES |\n' for key in FEATURES))
    layers.append({'id':'manifest','path':manifest.name,'sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
                   'units':'configuration contract','crs':'not spatial','native_resolution_m':None,
                   'spatial_support':'scenario_definition','coverage_rule':'Surat fixture',
                   'missing_value_rule':'fail'})
    return {'schema_version':1,'status':'frozen','engine_family':'1.8','policy_id':'fixture-v1','city':'surat','canonical_manifest_source_id':'manifest',
            'baseline':{'terrain_sha256':'a'*64,'mesh_sha256':'b'*64},
            'forcing':{'kind':'observed_event','rainfall':'gross','losses_preapplied':False,'source_id':'rain'},
            'infiltration':{'enabled':True,'application':'surface_operator','formulation':'storage_horton_v1',
                            'parameter_source_id':'parameters'},
            'soil':{'source_class':'global_map','source_id':'soil','parameter_mapping':'declared recipe',
                    'storage_reference':'wilting_point'},
            'initial_moisture':{'mode':'reanalysis','source_id':'moisture','storage_reference':'wilting_point'},
            'drainage':{'mode':'closed','lower_boundary_evidence':'fixture impermeable lower boundary'},
            'surface_accounting':{'infiltration_area':'pervious_area','water_channel_infiltration':'zero',
                                  'roof_runoff':'plan_rain_over_open_storage',
                                  'pervious_area_scaled_once':True,'impervious_source_id':'impervious'},
            'features':features,'datasets':layers}


def validate(policy,tmp_path):
    return validate_paper_policy(policy,city='surat',root=tmp_path,
                                 expected_formulation='storage_horton_v1',expected_engine_family='1.8')


def test_frozen_inputs_verified_without_claiming_observation_skill(policy,tmp_path):
    receipt=validate(policy,tmp_path)
    assert receipt['paper_configuration_preflight']=='PASS'
    assert receipt['observation_validation']=='NOT_ESTABLISHED_BY_PREFLIGHT'
    assert len(receipt['verified_datasets'])==6


@pytest.mark.parametrize(('section','key','value','reason'),[
    ('infiltration','enabled',False,'must be enabled'),
    ('infiltration','formulation','different_law','does not match'),
    ('forcing','losses_preapplied',True,'double-count'),
    ('initial_moisture','storage_reference','field_capacity','different storage references'),
    ('initial_moisture','mode','prescribed_scenario','evidence-based antecedent'),
    ('drainage','mode','unknown','lower-boundary'),
    ('surface_accounting','pervious_area_scaled_once',False,'exactly once'),
    ('surface_accounting','roof_runoff','discard_roofs','mass-conserving'),
])
def test_inconsistent_physics_is_blocked(policy,tmp_path,section,key,value,reason):
    policy[section][key]=value
    with pytest.raises(PaperPolicyError,match=reason):validate(policy,tmp_path)


def test_changed_source_file_cannot_reuse_manifest(policy,tmp_path):
    (tmp_path/'soil.data').write_bytes(b'changed conductivity field')
    with pytest.raises(PaperPolicyError,match='hash differs'):validate(policy,tmp_path)


def test_missing_soil_data_cannot_pass(policy,tmp_path):
    (tmp_path/'soil.data').unlink()
    with pytest.raises(PaperPolicyError,match='unavailable'):validate(policy,tmp_path)


def test_missing_feature_audit_and_exposure_only_claims_are_blocked(policy,tmp_path):
    del policy['features']['D3']
    with pytest.raises(PaperPolicyError,match='stable manifest IDs'):validate(policy,tmp_path)


def test_available_but_unwired_buildings_need_declared_exclusion(policy,tmp_path):
    policy['features']['B3']={'representation':'exposure_only','data_status':'available',
                                    'source_id':'impervious','reason':'Counted buildings only'}
    with pytest.raises(PaperPolicyError,match='not used hydraulically'):validate(policy,tmp_path)
    policy['features']['B3']['hydraulic_exclusion_rationale']='Declared scale limitation, restricted claim scope'
    with pytest.raises(PaperPolicyError,match='canonical manifest'):
        validate(policy,tmp_path)


def test_draining_boundary_requires_threshold_and_flux_ledger(policy,tmp_path):
    policy['drainage'].update(mode='draining',source_id='soil')
    policy['features']['C2']['lower_boundary']='draining'
    with pytest.raises(PaperPolicyError,match='field-capacity threshold'):validate(policy,tmp_path)
    policy['drainage']['threshold']='field_capacity'
    with pytest.raises(PaperPolicyError,match='separate cumulative flux'):validate(policy,tmp_path)
    policy['drainage']['separate_cumulative_flux_ledger']=True
    validate(policy,tmp_path)


def test_literature_prior_cannot_masquerade_as_mapped_soil(policy,tmp_path):
    policy['soil']['source_class']='literature_prior'
    with pytest.raises(PaperPolicyError,match='data-gap justification'):validate(policy,tmp_path)


def test_source_resolution_is_retained_and_nonspatial_forcing_is_explicit(policy,tmp_path):
    policy['datasets'][0].update(native_resolution_m=None,spatial_support='time_series')
    validate(policy,tmp_path)
    policy['datasets'][1]['native_resolution_m']=None
    with pytest.raises(PaperPolicyError,match='native resolution'):validate(policy,tmp_path)


def test_comparison_fingerprint_ignores_arm_label_but_detects_soil_change(policy):
    other=deepcopy(policy);other['project_arm']='AB';other['policy_id']='arm-AB'
    assert baseline_digest(other)==baseline_digest(policy)
    other['initial_moisture']['source_id']='another_moisture_field'
    assert baseline_digest(other)!=baseline_digest(policy)


def test_road_conditioned_baseline_is_a_required_separate_audit(policy,tmp_path):
    del policy['features']['F2']
    with pytest.raises(PaperPolicyError,match='stable manifest IDs'):
        validate(policy,tmp_path)


def test_descriptive_alias_cannot_silently_replace_stable_feature_id(policy,tmp_path):
    policy['features']['roads']=policy['features'].pop('D3')
    with pytest.raises(PaperPolicyError,match='stable manifest IDs'):
        validate(policy,tmp_path)


def test_all_not_applicable_cannot_pass_an_enabled_physical_configuration(policy,tmp_path):
    for feature in policy['features'].values():
        feature.update(representation='not_applicable',data_status='not_applicable',reason='unsupported')
    with pytest.raises(PaperPolicyError,match='Mandatory physical feature'):
        validate(policy,tmp_path)


def test_canonical_manifest_prevents_self_declared_city_status(policy,tmp_path):
    policy['features']['D6']={'representation':'excluded','data_status':'available',
                              'reason':'self declared','decision_reference':'arbitrary'}
    with pytest.raises(PaperPolicyError,match='canonical manifest'):
        validate(policy,tmp_path)


def test_feature_content_must_match_physical_source_and_soil_law(policy,tmp_path):
    policy['features']['C2']['formulation']='another_law'
    with pytest.raises(PaperPolicyError,match='actual soil law'):
        validate(policy,tmp_path)


def test_decision_section_cannot_supply_feature_rows():
    from floodastra.paper_policy import manifest_city_rows
    with pytest.raises(PaperPolicyError,match='exact A1-F2'):
        manifest_city_rows('## H. Decisions\n| # | Item | Surat |\n'+''.join(f'| {key} | Wrong section | RES |\n' for key in FEATURES),'surat')
