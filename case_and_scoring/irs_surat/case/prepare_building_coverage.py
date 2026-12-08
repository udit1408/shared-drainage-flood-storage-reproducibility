"""CPU-only preparation of mesh-pinned Surat building overlap; no simulation."""
import argparse,json,time
from pathlib import Path
import numpy as np
from floodastra.io.mike_mesh import read_mike_mesh
from floodastra.mesh.cleanup import collapse_slivers
from floodastra.mesh.edges import build_edges
from floodastra.core.triangular_backend import _orient_triangles_ccw
import surat_case as sc
from building_coverage import load_or_build

p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
p.add_argument('--repair-invalid',action='store_true',help='Record GEOS make_valid for every invalid source feature; never modify sources')
a=p.parse_args()
t=time.perf_counter()
mesh=read_mike_mesh(sc.S2DIR/'creek_model_redesign_Flooding/creek_model_redesign.mesh')
xy,z,code,tri,mapping=collapse_slivers(mesh.nodes_xy,mesh.node_z,mesh.triangles,sc.SLIVER_MIN_LENGTH_M,mesh.node_code)
ori,_=_orient_triangles_ccw(xy,tri);*_,edges=build_edges(xy,ori)
files=list((sc.LAB/'irs_surat/derived/external/ms_buildings').glob('*.csv.gz'))
print(json.dumps({'phase':'cleaned_mesh_ready','cells':len(tri),'edges':len(edges),'wall_s':time.perf_counter()-t}),flush=True)
data,meta=load_or_build(a.out,xy,tri,edges,files,repair_invalid=a.repair_invalid)
q=np.quantile(data['building_fraction'],[0,.5,.9,.95,.99,1])
meta['total_preparation_wall_s']=time.perf_counter()-t;meta['building_fraction_quantiles']=q.tolist()
a.out.with_suffix('.receipt.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps(meta),flush=True)
