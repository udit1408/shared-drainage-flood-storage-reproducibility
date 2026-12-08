import numpy as np
import pytest
from shapely.geometry import box,Polygon
from building_coverage import coverage,mesh_digest

XY=np.array([[0.,0.],[2.,0.],[2.,2.],[0.,2.]])
TRI=np.array([[0,1,2],[0,2,3]])
EDGES=np.array([[0,1],[1,2],[0,2],[2,3],[0,3]])


def test_building_crossing_two_cells_is_clipped_and_edge_opening_is_geometric():
    data=coverage(XY,TRI,EDGES,[box(.5,.5,1.5,1.5)])
    np.testing.assert_allclose(data['building_fraction'],[.25,.25])
    np.testing.assert_allclose(data['edge_open_fraction'],[1.,1.,.5,1.,1.])
    assert data['occupied_area_m2'].sum()==pytest.approx(1.)


def test_duplicate_and_overlapping_footprints_are_unioned_not_added():
    a=box(.5,.5,1.5,1.5);b=box(1.,.5,1.75,1.5)
    data=coverage(XY,TRI,EDGES,[a,a,b])
    assert data['occupied_area_m2'].sum()==pytest.approx(a.union(b).area)
    assert np.all(data['building_fraction']<=1)


def test_holes_are_open_space_and_full_coverage_is_not_silently_floored():
    ring=Polygon([(0,0),(2,0),(2,2),(0,2)],holes=[[(.5,.5),(1.5,.5),(1.5,1.5),(.5,1.5)]])
    data=coverage(XY,TRI,EDGES,[ring])
    assert data['occupied_area_m2'].sum()==pytest.approx(3.)
    np.testing.assert_allclose(data['edge_open_fraction'],[0.,0.,.5,0.,0.])
    full=coverage(XY,TRI,EDGES,[box(-1,-1,3,3)])
    np.testing.assert_array_equal(full['building_fraction'],[1.,1.])


def test_cache_mesh_identity_changes_with_coordinates_and_topology():
    baseline=mesh_digest(XY,TRI)
    assert mesh_digest(XY+.1,TRI)!=baseline
    assert mesh_digest(XY,TRI[::-1])!=baseline


def test_missing_buildings_and_invalid_geometries_fail_closed():
    with pytest.raises(ValueError,match='No footprints'):coverage(XY,TRI,EDGES,[])
    bow=Polygon([(0,0),(2,2),(0,2),(2,0)])
    with pytest.raises(ValueError,match='Invalid footprint'):coverage(XY,TRI,EDGES,[bow])


def test_invalid_source_repairs_are_explicit_and_do_not_modify_inputs(tmp_path):
    import gzip,json,hashlib
    from pyproj import Transformer
    from building_coverage import read_footprints,source_records
    path=tmp_path/'footprints.csv.gz'
    geometry={'type':'Polygon','coordinates':[[[72.8,21.1],[72.801,21.101],[72.8,21.101],[72.801,21.1],[72.8,21.1]]]}
    with gzip.open(path,'wt') as stream:stream.write(json.dumps({'geometry':geometry})+'\n')
    records=source_records([path]);before=hashlib.sha256(path.read_bytes()).hexdigest()
    t=Transformer.from_crs(4326,32643,always_xy=True)
    x,y=t.transform([72.79,72.81],[21.09,21.11]);nodes=np.array(list(zip(x,y)))
    with pytest.raises(ValueError,match='invalid footprint'):
        read_footprints(records,nodes)
    polygons,meta=read_footprints(records,nodes,repair_invalid=True)
    assert len(polygons)==1 and polygons[0].is_valid
    assert len(meta['repairs'])>=1 and meta['repairs'][0]['line']==1
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before


def test_cache_rejects_changed_sources_mesh_or_edge_order(tmp_path,monkeypatch):
    import building_coverage as bc
    source=tmp_path/'source.csv.gz';source.write_bytes(b'fixture source bytes')
    monkeypatch.setattr(bc,'read_footprints',lambda *a,**kw:([box(.5,.5,1.5,1.5)],{'fixture':True}))
    path=tmp_path/'coverage.npz'
    original,_=bc.load_or_build(path,XY,TRI,EDGES,[source])
    cached,_=bc.load_or_build(path,XY,TRI,EDGES,[source])
    np.testing.assert_array_equal(cached['building_fraction'],original['building_fraction'])
    for xy,tri,edges in [(XY+.1,TRI,EDGES),(XY,TRI,EDGES[::-1])]:
        with pytest.raises(ValueError,match='differs'):
            bc.load_or_build(path,xy,tri,edges,[source])
    source.write_bytes(b'changed footprint data')
    with pytest.raises(ValueError,match='differs'):
        bc.load_or_build(path,XY,TRI,EDGES,[source])


def test_overlap_measure_is_stable_at_utm_coordinate_magnitudes():
    from shapely import affinity
    footprints=[box(.3,.4,1.5,1.7),box(.6,.7,1.8,1.9)]
    reference=coverage(XY,TRI,EDGES,footprints)
    shift=np.array([710000.,2340000.])
    moved=coverage(XY+shift,TRI,EDGES,[affinity.translate(g,*shift) for g in footprints])
    np.testing.assert_allclose(moved['building_fraction'],reference['building_fraction'],atol=1.e-8)
    np.testing.assert_allclose(moved['edge_open_fraction'],reference['edge_open_fraction'],atol=1.e-8)
