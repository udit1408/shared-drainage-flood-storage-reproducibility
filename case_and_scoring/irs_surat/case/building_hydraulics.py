"""Explicit building storage/obstruction and conservative roof-rain routing.

The 0.95 wall threshold follows the existing Gurugram rule, not a measured
permeability. Geometry remains separately preserved at its exact raw coverage.
"""
import numpy as np
import shapely


def hydraulic_fields(fraction,edge_open,area,centroids,*,wall_fraction=.95,edge_left=None,edge_right=None,edge_length=None,geometric_length=None,min_length_m=2.):
    fraction=np.asarray(fraction,dtype=np.float64)
    edge_open=np.asarray(edge_open,dtype=np.float64)
    area=np.asarray(area,dtype=np.float64);centroids=np.asarray(centroids,dtype=np.float64)
    if not 0.<wall_fraction<1.:raise ValueError('Declare a wall fraction strictly between zero and one.')
    if fraction.shape!=area.shape or centroids.shape!=(len(area),2):raise ValueError('Building fields are not mesh aligned.')
    if not all(np.isfinite(a).all() for a in (fraction,edge_open,area,centroids)) or np.any(area<=0):
        raise ValueError('Non-finite or invalid building mesh fields.')
    if np.any((fraction<0)|(fraction>1)) or np.any((edge_open<0)|(edge_open>1)):
        raise ValueError('Building fractions must lie in [0,1].')
    active=fraction<wall_fraction
    # Positive inactive storage is only an engine layout placeholder.
    porosity=np.clip(1.-fraction,1.-wall_fraction,1.)
    edge_open=edge_open.copy()
    quality={}
    if edge_left is not None:
        left=np.asarray(edge_left,dtype=np.int64);right=np.asarray(edge_right,dtype=np.int64)
        length=np.asarray(edge_length,dtype=np.float64);geom=np.asarray(geometric_length,dtype=np.float64)
        if left.shape!=edge_open.shape or right.shape!=left.shape or length.shape!=left.shape or geom.shape!=area.shape:
            raise ValueError('Hydraulic quality fields are not mesh aligned.')
        if min_length_m<=0 or not np.isfinite(length).all() or np.any(length<=0) or not np.isfinite(geom).all() or np.any(geom<=0):
            raise ValueError('Invalid hydraulic quality lengths.')
        def perimeter(opening):
            w=length*opening;interior=right>=0
            return np.bincount(left,weights=w,minlength=len(area))+np.bincount(right[interior],weights=w[interior],minlength=len(area))
        perim=perimeter(edge_open)
        hyd=np.divide(2*area*porosity,perim,out=np.full_like(area,np.inf),where=perim>0)
        poor=active&((hyd<min_length_m)|(geom<min_length_m))
        quality={'minimum_length_rule_m':float(min_length_m),'quality_filtered_cells':int(poor.sum()),
                 'hydraulic_min_before_m':float(hyd[active].min())}
        active &= ~poor
        # Every face touching an inactive cell is hydraulically closed. Isolated
        # active cells are removed too; their rain is routed below, not discarded.
        for _ in range(len(area)+1):
            closed=~active[left];interior=right>=0
            closed[interior] |= ~active[right[interior]]
            edge_open[closed]=0.
            perim=perimeter(edge_open)
            isolated=active&(perim==0)
            if not isolated.any():break
            active[isolated]=False
        quality['enclosed_filtered_cells']=int((fraction<wall_fraction).sum()-poor.sum()-active.sum())
        if active.any():
            after=2*area[active]*porosity[active]/perim[active]
            quality['hydraulic_min_after_m']=float(after.min())
        quality['closed_inactive_faces']=int(closed.sum())
    if not active.any():raise ValueError('Entire mesh is blocked; no roof-runoff recipient.')
    rain=active.astype(np.float64)
    inactive=np.flatnonzero(~active);acts=np.flatnonzero(active)
    if inactive.size:
        tree=shapely.STRtree(shapely.points(centroids[acts]))
        # Choose the lowest target-cell ID when multiple centroids are equally near.
        pairs,distance=tree.query_nearest(shapely.points(centroids[inactive]),all_matches=True,return_distance=True)
        source,target=pairs
        recipients=np.full(len(inactive),len(area),dtype=np.int64)
        np.minimum.at(recipients,source,acts[target])
        if np.any(recipients>=len(area)):raise ValueError('Unroutable roof rain.')
        np.add.at(rain,recipients,area[inactive]/area[recipients])
        max_distance=float(distance.max())
    else:max_distance=0.
    if not np.isclose(np.dot(rain,area),area.sum(),rtol=1.e-12,atol=1.e-8):
        raise ValueError('Roof-rain area redistribution fails conservation.')
    info={'method':'exact area/edge coverage; near-full cells inactive; nearest-active roof redistribution',
          'wall_fraction':wall_fraction,'porosity_floor':1.-wall_fraction,
          'active_porosity_regularised_cells':int((active&((1.-fraction)<(1.-wall_fraction))).sum()),
          'inactive_cells':int(inactive.size),'inactive_plan_area_m2':float(area[inactive].sum()),
          'fully_closed_edges':int((edge_open==0).sum()),'rain_plan_area_m2':float(np.dot(rain,area)),
          'roof_routing_max_distance_m':max_distance,'tie_rule':'lowest active cell ID',
          'rain_rule':'total plan rainfall; inactive roof area added to nearest active cell',
          'not_measured_permeability':True,**quality}
    return {'active_mask':active.astype(np.float32),'storage_porosity':porosity.astype(np.float32),
            'edge_open_fraction':edge_open.astype(np.float32),'rainfall_cell_factor':rain,'info':info}


def reattach_bank_cells(cells,active,centroids):
    """Preserve every bank node, crest and length; relocate blocked cell endpoints only."""
    cells=np.asarray(cells,dtype=np.int64);active=np.asarray(active)>0.5
    moved=~active[cells];result=cells.copy();dist=np.zeros(len(cells),np.float64)
    if moved.any():
        acts=np.flatnonzero(active)
        if not acts.size:raise ValueError('No active bank recipient.')
        xy=np.asarray(centroids);tree=shapely.STRtree(shapely.points(xy[acts]))
        pairs,d=tree.query_nearest(shapely.points(xy[cells[moved]]),all_matches=True,return_distance=True)
        targets=np.full(int(moved.sum()),len(active),np.int64)
        np.minimum.at(targets,pairs[0],acts[pairs[1]])
        result[moved]=targets
        dist[moved]=np.linalg.norm(xy[cells[moved]]-xy[targets],axis=1)
    return result,dist
