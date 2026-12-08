"""Optional runtime locality; original mesh/cell IDs remain the output contract."""
import numpy as np
from dataclasses import replace
CELL=('bed_elevation_m','manning_n','cell_area_m2','characteristic_length_m','active_mask','storage_porosity')
EDGE=('edge_normal_x','edge_normal_y','edge_length_m','boundary_code','edge_open_fraction','edge_barrier_crest_m','edge_left_dx_m','edge_left_dy_m','edge_right_dx_m','edge_right_dy_m','edge_second_order')
def ordered(topology,xy):
    xy=np.asarray(xy,dtype=np.float64)
    if xy.shape!=(topology.cell_count,2) or not np.isfinite(xy).all():
        raise ValueError('Morton layout requires finite mesh-aligned centroids.')
    if len(xy)==0:raise ValueError('Empty topology cannot be ordered.')
    scale=np.maximum(np.ptp(xy,axis=0),1.)
    ij=np.clip((xy-xy.min(axis=0))/scale*65535,0,65535).astype(np.uint64)
    key=np.zeros(len(xy),np.uint64)
    for bit in range(16):
        key|=((ij[:,0]>>bit)&1)<<(2*bit)
        key|=((ij[:,1]>>bit)&1)<<(2*bit+1)
    cells=np.argsort(key,kind='stable');inv=np.empty(len(cells),np.int64);inv[cells]=np.arange(len(cells))
    left=inv[np.asarray(topology.edge_left_cell)];right=np.asarray(topology.edge_right_cell)
    right=np.where(right>=0,inv[np.maximum(right,0)],right)
    edge=np.argsort(np.minimum(left,np.where(right>=0,right,left)),kind='stable')
    einv=np.empty(len(edge),np.int64);einv[edge]=np.arange(len(edge))
    kw={}
    for k in CELL:
        a=getattr(topology,k)
        if a is not None:
            a=np.asarray(a);kw[k]=a if a.ndim==0 else a[cells]
    kw.update({k:np.asarray(getattr(topology,k))[edge] for k in EDGE if getattr(topology,k) is not None})
    kw.update(edge_left_cell=left[edge],edge_right_cell=right[edge])
    if topology.cell_edges is not None:
        ce=np.asarray(topology.cell_edges)[cells];kw['cell_edges']=np.where(ce>=0,einv[np.maximum(ce,0)],ce)
    return replace(topology,**kw),cells,inv,edge,einv

class ReorderedForcing:
    def __init__(self,base,cells,edge,xp):
        self.base=base;self.cells=xp.asarray(cells);self.edge=xp.asarray(edge)
        self.rainfall_cell_factor=None if base.rainfall_cell_factor is None else np.asarray(base.rainfall_cell_factor)[cells]
    def __getattr__(self,key):return getattr(self.base,key)
    def forcing(self,t,dt,xp):
        f=self.base.forcing(t,dt,xp);kw={}
        for k in ('rainfall_rate_mps','infiltration_capacity_mps','evaporation_rate_mps'):
            a=getattr(f,k)
            if getattr(a,'ndim',0)>0:kw[k]=a[self.cells]
        if getattr(f.boundary_stage_m,'ndim',0)>0:kw['boundary_stage_m']=f.boundary_stage_m[self.edge]
        return replace(f,**kw)

    def stage_at(self,t,xp):
        stage=self.base.stage_at(t,xp)
        return stage if stage is None or getattr(stage,'ndim',0)==0 else stage[self.edge]


def prepare(case,xp):
    """Return a runtime view and inverse map; never mutate canonical case objects."""
    import copy,hashlib
    from floodastra.coupling.channel_surface import BankCoupling
    topo,cells,inverse,edges,edge_inverse=ordered(case.topology_host,case.centroids)
    runtime=copy.copy(case)
    runtime.topology_host=topo
    for name in ('centroids','cell_area','h0','triangles'):
        setattr(runtime,name,np.asarray(getattr(case,name))[cells])
    if hasattr(case,'element_map'):
        mapping=np.asarray(case.element_map)
        runtime.element_map=np.where(mapping>=0,inverse[np.maximum(mapping,0)],mapping)
    runtime.forcing=ReorderedForcing(case.forcing,cells,edges,xp)
    c=case.coupling
    runtime.coupling=BankCoupling(c.node,inverse[c.cell],c.crest_m,c.length_m,c.coefficient)
    receipt={'mode':'morton','physical_mesh_unchanged':True,'public_output_cell_ids':'original',
             'cell_count':len(cells),'edge_count':len(edges),
             'cell_new_to_old_sha256':hashlib.sha256(cells.astype('<i8').tobytes()).hexdigest(),
             'edge_new_to_old_sha256':hashlib.sha256(edges.astype('<i8').tobytes()).hexdigest()}
    return runtime,inverse,receipt
