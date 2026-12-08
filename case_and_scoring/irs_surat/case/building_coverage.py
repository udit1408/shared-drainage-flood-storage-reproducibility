"""Exact unioned building overlap on the cleaned Surat mesh (case preparation).

Hydraulic coverage is separate from centroid-assigned building exposure. Polygon
holes and overlapping/duplicate footprints are retained correctly. A positive
storage regularisation is a declared model choice, never hidden in this cache.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import shapely
from shapely.geometry import shape
from pyproj import Transformer


METHOD='clipped_union_area_and_edge_length_v1'


def mesh_digest(nodes_xy, triangles):
    h=hashlib.sha256()
    for a in (np.asarray(nodes_xy,dtype='<f8'),np.asarray(triangles,dtype='<i8')):
        h.update(str(a.shape).encode());h.update(a.tobytes(order='C'))
    return h.hexdigest()


def _union_measure(targets, footprints, tree, *, area, batch_size=4096):
    """Clip then union per target: overlapping sources cannot double-count."""
    values=np.zeros(len(targets),dtype=np.float64)
    for start in range(0,len(targets),batch_size):
        batch=targets[start:start+batch_size]
        pairs=tree.query(batch,predicate='intersects')
        if not pairs.size:continue
        local,source=pairs
        clipped=shapely.intersection(batch[local],footprints[source])
        order=np.argsort(local,kind='stable');local=local[order];clipped=clipped[order];source=source[order]
        keys,first,counts=np.unique(local,return_index=True,return_counts=True)
        single=counts==1
        measure=shapely.area if area else shapely.length
        values[start+keys[single]]=measure(clipped[first[single]])
        for key,offset,count in zip(keys[~single],first[~single],counts[~single]):
            # Union source polygons BEFORE clipping once. Unioning separately clipped
            # line fragments can double-count nearly coincident segments at UTM precision.
            merged=shapely.union_all(footprints[source[offset:offset+count]])
            values[start+key]=measure(shapely.intersection(batch[key],merged))
    return values


def coverage(nodes_xy,triangles,edge_nodes,footprints_xy):
    """Return raw footprint fraction and edge opening, with no porosity floor."""
    xy=np.asarray(nodes_xy,dtype=np.float64)
    tris=np.asarray(triangles,dtype=np.int64);edges=np.asarray(edge_nodes,dtype=np.int64)
    polygons=shapely.polygons(xy[tris])
    cell_area=shapely.area(polygons)
    if np.any(cell_area<=0) or not np.isfinite(cell_area).all():
        raise ValueError('Building coverage requires finite, positive-area cleaned triangles.')
    lines=shapely.linestrings(xy[edges]);length=shapely.length(lines)
    if np.any(length<=0):raise ValueError('Degenerate mesh edge.')
    buildings=np.asarray(footprints_xy,dtype=object)
    if len(buildings)==0:
        raise ValueError('No footprints intersect this mesh; do not silently treat missing data as no buildings.')
    if not shapely.is_valid(buildings).all():raise ValueError('Invalid footprint geometry; repair with a recorded source receipt.')
    if np.any(~np.isin(shapely.get_type_id(buildings),[3,6])):
        raise ValueError('Footprints must be polygons or multipolygons.')
    tree=shapely.STRtree(buildings)
    occupied=_union_measure(polygons,buildings,tree,area=True)
    blocked=_union_measure(lines,buildings,tree,area=False)
    if np.any(occupied>cell_area+1.e-7) or np.any(blocked>length+1.e-7):
        raise ValueError(f'Unioned footprint measure exceeds target geometry: area excess {float((occupied-cell_area).max()):.12g} m2; edge excess {float((blocked-length).max()):.12g} m.')
    return {'building_fraction':np.clip(occupied/cell_area,0.,1.),
            'edge_open_fraction':np.clip(1.-blocked/length,0.,1.),
            'occupied_area_m2':occupied,'cell_area_m2':cell_area,
            'mesh_sha256':mesh_digest(xy,tris),
            'edge_sha256':hashlib.sha256(np.asarray(edges,dtype='<i8').tobytes()).hexdigest()}


def source_records(files):
    records=[]
    for p in sorted(map(Path,files)):
        with p.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
        records.append({'path':str(p.resolve()),'sha256':sha,'bytes':p.stat().st_size})
    if not records:raise ValueError('No building footprint sources supplied.')
    return records


def read_footprints(records,nodes_xy,*,repair_invalid=False):
    """Read complete GeoJSON geometries, including holes and multipolygons."""
    to_ll=Transformer.from_crs(32643,4326,always_xy=True)
    to_xy=Transformer.from_crs(4326,32643,always_xy=True)
    xy=np.asarray(nodes_xy);x0,y0=xy.min(0);x1,y1=xy.max(0)
    # Geographic envelope contains all four transformed corners of this local domain.
    xx,yy=to_ll.transform([x0,x0,x1,x1],[y0,y1,y0,y1])
    bounds=(min(xx),min(yy),max(xx),max(yy))
    def polygon_parts(g):
        if g.geom_type=='Polygon':yield g
        elif hasattr(g,'geoms'):
            for part in g.geoms:yield from polygon_parts(part)
    footprints=[];seen=kept=0;repairs=[]
    for record in records:
        with gzip.open(record['path'],'rt') as stream:
            for line_number,line in enumerate(stream,1):
                seen+=1
                try:
                    feature=json.loads(line);g=feature['geometry']
                    # Only numeric coordinate bounds are used to reject out-of-domain geometry.
                    def vertices(value):
                        if isinstance(value[0],(int,float)):yield value[:2]
                        else:
                            for part in value:yield from vertices(part)
                    coords=np.asarray(list(vertices(g['coordinates'])),dtype=np.float64)
                    if not np.isfinite(coords).all():raise ValueError('Non-finite coordinates')
                    lo=coords.min(0);hi=coords.max(0)
                    if hi[0]<bounds[0] or lo[0]>bounds[2] or hi[1]<bounds[1] or lo[1]>bounds[3]:continue
                    polygon=shape(g)
                    if polygon.is_empty:raise ValueError('Empty footprint')
                    if not polygon.is_valid:
                        if not repair_invalid:raise ValueError('Empty/invalid footprint')
                        reason=shapely.is_valid_reason(polygon)
                        old_area=polygon.area
                        polygon=shapely.make_valid(polygon)
                        parts=list(polygon_parts(polygon))
                        if not parts:raise ValueError('Repair has no polygonal area')
                        polygon=shapely.union_all(parts)
                        repairs.append({'path':record['path'],'line':line_number,'reason':reason,
                                        'method':'GEOS make_valid; retain polygonal components',
                                        'original_area_degrees2':old_area,'repaired_area_degrees2':polygon.area})
                    projected=shapely.transform(polygon,to_xy.transform,interleaved=False)
                    if not projected.is_valid:
                        if not repair_invalid:raise ValueError('Invalid footprint after projection')
                        reason=shapely.is_valid_reason(projected);old_area=projected.area
                        fixed=shapely.make_valid(projected);parts=list(polygon_parts(fixed))
                        if not parts:raise ValueError('Projected repair has no polygonal area')
                        projected=shapely.union_all(parts)
                        if not projected.is_valid:raise ValueError('Projected repair remains invalid')
                        repairs.append({'path':record['path'],'line':line_number,'reason':reason,
                                        'method':'GEOS make_valid after UTM projection; polygonal components',
                                        'original_area_m2':old_area,'repaired_area_m2':projected.area})
                    footprints.append(projected);kept+=1
                except (KeyError,ValueError,TypeError,IndexError) as exc:
                    raise ValueError(f"Invalid footprint {record['path']}:{line_number}: {exc}") from exc
    return footprints,{'source_features_read':seen,'bbox_retained':kept,'crs':'EPSG:32643',
                       'repair_policy':'recorded make_valid' if repair_invalid else 'fail; no silent repair',
                       'repairs':repairs,'source_crs':'EPSG:4326'}


def load_or_build(path,nodes_xy,triangles,edge_nodes,files,*,repair_invalid=False):
    """Verify mesh, edge order, source hashes and builder before reusing a cache."""
    path=Path(path);records=source_records(files)
    identity={'method':METHOD,'repair_invalid':repair_invalid,'builder_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'mesh_sha256':mesh_digest(nodes_xy,triangles),
              'edge_sha256':hashlib.sha256(np.asarray(edge_nodes,dtype='<i8').tobytes()).hexdigest(),
              'sources':records}
    if path.exists():
        with np.load(path,allow_pickle=False) as data:
            meta=json.loads(str(data['metadata_json']))
            if meta['identity']!=identity:raise ValueError('Building cache differs from cleaned mesh, sources or builder; choose a new cache path.')
            return {k:data[k].copy() for k in ('building_fraction','edge_open_fraction')},meta
    start=time.perf_counter();footprints,read_info=read_footprints(records,nodes_xy,repair_invalid=repair_invalid)
    data=coverage(nodes_xy,triangles,edge_nodes,footprints)
    meta={'identity':identity,'input':read_info,'build_wall_s':time.perf_counter()-start,
          'occupied_area_m2':float(data['occupied_area_m2'].sum()),
          'cells_with_buildings':int((data['building_fraction']>0).sum()),
          'fully_covered_cells':int((data['building_fraction']>=1.-1.e-12).sum()),
          'blocked_edges':int((data['edge_open_fraction']<1.).sum()),
          'porosity_floor_applied':False}
    path.parent.mkdir(parents=True,exist_ok=True)
    # No canonical cache is overwritten, even by an overlapping case-build process.
    with path.open('xb') as stream:
        np.savez_compressed(stream,building_fraction=data['building_fraction'],
                            edge_open_fraction=data['edge_open_fraction'],metadata_json=json.dumps(meta,sort_keys=True))
    return data,meta
