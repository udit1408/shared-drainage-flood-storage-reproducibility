# ADR-0015: Node-link 1D network importer

- Status: proposed (2026-10-27, branch `feat/r1.6-lts`)
- Context: Navsari's drain / channel network is delivered as a contract (`copernicus_links.geojson`, `copernicus_nodes.csv`, bank interfaces on solver cell groups, chamber storage). The Navsari case driver builds its network through the old engine's builder; a reusable engine importer avoids case-side network code and catches contract errors early.

## Decisions

1. `floodastra.io.nodelink.build_nodelink(links_geojson, nodes_csv, ...)` returns a `NodeLinkModel`: `ChannelNetwork` (one `SectionTable` per link with conveyance), exact node volume tables (`to_arrays` uses them), `Structures`, fixed-level (boundary port) nodes, owner class per node, rain areas, outlets, merge map and a report.
2. **Section types** from the contract fields: box (`covered` or `bud_type` BX; W x H closed, Preissmann slot, c = 30 m/s), trapezoid (TR), U (PU), creek (`kind` receiving_channel), rect (other open links). Open sections continue with vertical walls above their top. Trapezoids default to the contract's equivalent rectangle W x H (the BTr2 variant documents "open lined trapezoids as equivalent rectangles"); `trapezoid="top_width"` uses bed `bud_bed_width_m` and top width W, falling back to the rectangle where the bed is missing or wider than the top (138 withdrawn resizes on BTr2), counted in the report.
3. **Conveyance** embeds Manning friction and the minor loss: 1/K^2 = n^2 / (A^2 R^(4/3)) + K_m / (2 g L A^2), so the engine's semi-implicit friction term equals friction + minor loss.
4. **Node storage**: half of each incident link's flow area x length, plus manhole and junction clear areas (open) and chamber plan areas (closed to the crown, slot above), tabulated exactly at the node levels.
5. **Structures**: listed flap links become FLAP_WEIR (or FLAP_GATE); links with a culvert inlet configuration become CULVERT with K = max(1, K_m + 2 g n^2 L / R_full^(4/3)).
6. **One owner per node** (port > creek > plot entry > drain): bank pairs inherit their node's owner, so exchange groups are disjoint and complete (the junction double-count trap).
7. **Short-link merge** (`min_link_length_m`): a non-structure link shorter than the threshold is removed and its two nodes merged (union-find; storage, rain areas and bank pairs add; the lower invert is kept). This removes the stub links that set a millimetre-scale explicit 1D step (Navsari 0.006 m links; Courant step 0.0008 s at 3 m depth).
8. `attach_bank_interfaces(...)` spreads interfaces on cell groups over the groups' triangles by area (total bank length kept), follows merged nodes and optionally a triangle map (sliver collapse), and raises the crest to the cell bed.
9. **Validation**: unknown or duplicate ids, self-loops, non-positive or non-finite lengths, widths, heights, Manning n, missing fields, unknown flap or outlet links raise `ContractError` naming the field and ids.

## Evidence

- `tests/unit/test_nodelink.py` (11 tests): geometry by type, storage, conveyance, structures, owners, short-link merge (still water stays still on the merged network), group interfaces (length kept, disjoint groups), contract errors.
- Real Navsari contract `benchmark_suite/contracts/BUD_BTr2` (read only, not run): 6,499 links, 6,421 nodes; sections box 3,387, trapezoid 1,330, U 1,040, creek 622, rect 120; 3 flap links, 110 culverts; 1 fixed-level node; owners port 1 / creek 614 / plot entry 1,944 / drain 3,862; 943,497 bank pairs, 113,779 m of bank on the original triangles. With a 2 m merge: 6,397 links and 6,319 nodes (102 merged), shortest remaining non-structure link 15 m in the synthetic case and 0.08 m (structures) on BTr2; Courant step at 3 m depth 0.0008 s -> 0.010 s. Load time 1-2 s.

## Consequences

- Navsari's own build (`build_network.py`) remains the reference for its runs; the importer reproduces the contract-level structure and differs in node storage detail (the old builder's storage components).
- Not done: raised link openings (179 on BTr2), box portal pools, orifice-limited bank interfaces.
