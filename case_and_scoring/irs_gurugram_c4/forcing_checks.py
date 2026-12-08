"""Audit actual loaded forcing, rather than just downloaded file presence."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import hashlib,json,re
import numpy as np
import pandas as pd
from floodastra.paper_policy import PaperPolicyError

def check_forcing(case,event,policy,path):
    root=Path(path).parent;rows=[]
    sources={d['id']:Path(d['path']) for d in policy['datasets']}
    sources={k:(v if v.is_absolute() else root/v) for k,v in sources.items()}
    def check(identity,ok,evidence):
        rows.append(dict(id=identity,status='PASS' if bool(ok) else 'HOLD',evidence=evidence))
    check('event_identity',policy['case_settings']['event']==event,event)
    rain=pd.read_csv(sources['rain']);starts=rain.start_min.to_numpy(float)*60;ends=rain.end_min.to_numpy(float)*60
    intensity=rain.intensity_mmhr.to_numpy(float)
    check('rain_intervals',np.isfinite(np.r_[starts,ends,intensity]).all() and np.all(ends>starts) and starts[0]==0 and np.array_equal(starts[1:],ends[:-1]) and np.all(intensity>=0),'Finite nonnegative contiguous intervals; minutes converted to seconds')
    depth=float(np.dot(ends-starts,intensity)/3600)
    expected_times=[]
    for a,b in zip(starts,ends):expected_times.extend([a+(.001 if expected_times else 0.),b])
    expected_times.append(float(ends[-1])+.001)
    series=case.forcing.rainfall_mps
    same=np.array_equal(series.times_s,np.array(expected_times)) and np.array_equal(series.values,np.r_[np.repeat(intensity,2),0.]/1000/3600)
    check('actual_rain_series',same,'Loaded runtime times/rates equal source hyetograph; mm/h to m/s exactly once')
    horizon=policy['baseline']['runtime']['horizon_s'];actual_depth=series.integral(0,horizon)*1000
    check('rain_integral',abs(actual_depth-depth)/max(depth,1)<1e-6,{'source_mm':depth,'runtime_mm':actual_depth,'relative_difference':(actual_depth-depth)/max(depth,1)})
    check('rain_zero_tail',series.values[-1]==0 and horizon>=ends[-1],{'last_rate_mps':float(series.values[-1]),'rain_end_s':float(ends[-1]),'horizon_s':horizon,'interpolation':'Piecewise linear with1ms transition; end value held outside record'})
    check('gross_rain',policy['forcing']['rainfall']=='gross' and policy['forcing']['losses_preapplied'] is False and policy['case_settings']['rain_scale']==1,'Gauge scaling is already in the pinned event file; soil losses applied only in surface operator')
    if policy['forcing']['kind']=='design_storm':
        # Design storms have no calendar window and no dated antecedent observation: check the declared scenario instead
        moisture=policy['initial_moisture']
        check('design_clock',starts[0]==0 and horizon>=ends[-1],{'rain_start_s':0.,'rain_end_s':float(ends[-1]),'horizon_s':horizon,'scenario_class':policy['forcing'].get('classification')})
        with np.load(sources[policy['soil']['source_id']]) as soil:at_fc=bool(np.array_equal(soil['theta_i'],soil['theta_fc']))
        check('antecedent_scenario',moisture['mode']=='prescribed_scenario' and bool(moisture.get('scenario_name')) and at_fc,{'mode':moisture['mode'],'scenario_name':moisture.get('scenario_name'),'theta_i_equals_theta_fc':at_fc})
    else:
        meta=json.loads((root/'inputs/rain/hyetographs_2026_summary.json').read_text())[event]
        local_start=datetime.fromisoformat(meta['window_ist'][0]).replace(tzinfo=ZoneInfo('Asia/Kolkata'))
        local_end=datetime.fromisoformat(meta['window_ist'][1]).replace(tzinfo=ZoneInfo('Asia/Kolkata'))
        check('event_clock',(local_end-local_start).total_seconds()==ends[-1],{'start_ist':local_start.isoformat(),'start_utc':local_start.astimezone(ZoneInfo('UTC')).isoformat(),'source_window_ist':meta['window_ist']})
        m=re.search(r'_(\d{8}T\d{4})Z',sources['moisture'].name)
        moisture_time=datetime.strptime(m[1],'%Y%m%dT%H%M').replace(tzinfo=ZoneInfo('UTC')) if m else None
        age=(local_start-moisture_time).total_seconds() if moisture_time else -1
        check('antecedent_time',0<=age<10800,{'source_utc':moisture_time.isoformat() if moisture_time else None,'age_before_start_s':age,'product':'GLDAS early product' if '_EP' in sources['moisture'].name else 'GLDAS standard product'})
    runon=json.loads(sources['runon_recipe'].read_text());entries=[x for x in runon['events'] if x['event']==event]
    entry=entries[0] if len(entries)==1 else {}
    digest=hashlib.sha256(sources['rain'].read_bytes()).hexdigest()
    actual_runon=root/f'{event}_external_inflow.csv'
    check('runon_event_source',entry.get('rainfall_sha256')==digest and sources['runon'].resolve()==actual_runon.resolve() and entry.get('sha256')==hashlib.sha256(actual_runon.read_bytes()).hexdigest(),'Same event rainfall drives the pinned perimeter-strip hydrograph;107mm design hydrograph not used as event forcing')
    q=case.ext_q;t=case.ext_times_s
    valid=q is not None and t is not None and len(t)>1 and np.isfinite(q).all() and np.all(q>=0) and np.all(np.diff(t)>0)
    check('runon_values',valid,'Finite nonnegative m3/s, strictly increasing seconds; dry tail explicitly included')
    if valid:
        volume=float(np.sum(.5*(q[1:]+q[:-1]).sum(axis=1)*np.diff(t)))
        check('runon_volume',abs(volume-entry['expected_coefficient_volume_m3'])/max(volume,1)<.01,{'runtime_integral_m3':volume,'expected_prior_volume_m3':entry['expected_coefficient_volume_m3'],'not_observed_inflow':True})
        check('runon_tail',np.all(q[-1]==0) and t[-1]>=ends[-1]+entry['max_lag_s'] and horizon>=t[-1],{'end_s':float(t[-1]),'lag_s':entry['max_lag_s'],'horizon_s':horizon})
        check('runon_receivers',np.all((case.ext_cells>=0)&(case.ext_cells<len(case.triangles))),'Every inflow receiver maps to an actual solver cell')
    rain_area=float(np.dot(case.cell_area,case.forcing.rainfall_cell_factor))
    check('rain_area_and_losses',rain_area>0 and policy['surface_accounting']['pervious_area_scaled_once'] and policy['surface_accounting']['roof_runoff']=='conservative_redistribution',{'effective_rain_area_m2':rain_area,'event_rain_volume_m3':rain_area*actual_depth/1000,'soil_area_is_separate_from_gross_rain_area':True})
    check('outputs_and_scoring',policy['baseline']['runtime']['snapshot_interval_s']==900 and policy['baseline']['runtime']['scoring_contract']=='bc3b89e','15-minute common outputs; committed observation tolerances unchanged')
    receipt={'event':event,'status':'PASS' if all(r['status']=='PASS' for r in rows) else 'HOLD','checks':rows,'declared_limitations':['Outside-runoff coefficients/lag/attenuation are inherited priors, not measured flow.','Tailwater uses the frozen production head assumptions, not a new event gauge.','Cold initial surface/drain state and soil-depth prior are declared; final observation skill remains unestablished.']}
    (root/f'{event}_forcing_preflight.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if receipt['status']!='PASS':raise PaperPolicyError('Forcing checklist HOLD: '+','.join(r['id'] for r in rows if r['status']=='HOLD'))
    return receipt
