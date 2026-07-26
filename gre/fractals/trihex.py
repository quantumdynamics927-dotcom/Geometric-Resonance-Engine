"""Tri-hexagonal Sierpinski fractal generator.

Generates a hexagonal/honeycomb macro layer with internal recursive triangular
Sierpinski refinement. The macro graph is a hexagonal lattice (honeycomb)
with degree-3 nodes; each macro cell contains a Sierpinski triangle whose
recursion depth decreases with distance from the centre.

Route name: "trihex"
Fractal name: "trihex_sierpinski"
"""

from typing import Dict, List, Set, Tuple

import numpy as np

from .base import FractalGenerator
from ..core.geometry import GeometryModel, Node, Edge, GeometryMeta
from ..core.exceptions import GeometryGenerationError


class TriHexSierpinskiGenerator(FractalGenerator):
    """Hexagonal macro layer with recursive Sierpinski internal structure.

    Macro layer: hexagonal lattice (honeycomb) with cube-coordinate ring layout.
    At radius r from centre, each hexagonal ring has 6r cells.
    Cells are small equilateral triangles arranged at the hex centres.

    Internal layer: each macro cell contains a Sierpinski IFS triangle.
    Cells at ring distance d from the centre use Sierpinski depth max(0, level - d).

    This produces a fractal-on-fractal structure: the hexagonal lattice
    provides degree-3 connectivity (honeycomb) while the internal triangular
    refinement provides the Sierpinski self-similarity.

    The degree-3 macro topology is expected to change the Laplacian eigenstructure
    compared to the degree-6 triangular routes (ifs, pascal_mod2), and may
    break the near-degeneracy observed between golden and silver angles.
    """

    def __init__(self, route: str = "trihex"):
        if route != "trihex":
            raise GeometryGenerationError(
                f"TriHexSierpinskiGenerator only supports route 'trihex', got {route!r}"
            )
        self.route = route

    @property
    def name(self) -> str:
        return "trihex_sierpinski"

    @property
    def hausdorff_dimension(self) -> float:
        # Weighted: macro hex lattice ~ 2D, internal Sierpinski ~ 1.585
        return np.log(3) / np.log(2)

    def routes(self) -> List[str]:
        return ["trihex"]

    def generate(self, level: int) -> GeometryModel:
        """Generate tri-hex Sierpinski fractal at given level.

        Args:
            level: Ring radius of the hexagonal macro lattice.
                   At ring r, there are 6r macro cells.
                   Each cell at distance d from centre uses Sierpinski depth max(0, level-d).
                   Level 0 = single central macro cell with full Sierpinski depth 0.

        Returns:
            GeometryModel with hexagonal macro topology and internal triangular refinement.
        """
        self.validate_level(level)

        # ---------- macro hex lattice via cube coordinates ----------
        # Cube coordinates (x, y, z) for hex grid; z = -x - y
        # Ring r contains cells with max(|x|, |y|, |z|) = r
        node_id_map: Dict[Tuple[int, int, int], int] = {}
        nodes: List[Node] = []
        edges: List[Edge] = []
        node_counter = 0

        def cube_to_pos(x: int, y: int, z: int) -> Tuple[float, float]:
            """Convert cube coords to 2D position (lattice units)."""
            q = x + 0.5 * y
            r = z + 0.5 * y
            return (float(q), float(r))

        def sierpinski_depth_for_ring(ring: int, max_level: int) -> int:
            """Sierpinski depth decreases with distance from centre."""
            return max(0, max_level - ring)

        def add_cell(x: int, y: int, z: int, ring: int, max_level: int) -> int:
            """Add a macro cell (triangle cluster) at cube coords. Returns cell_id."""
            nonlocal node_counter
            key = (x, y, z)
            if key in node_id_map:
                return node_id_map[key]

            cell_id = node_counter
            node_id_map[key] = cell_id
            nodes.append(Node(
                id=cell_id,
                position=cube_to_pos(x, y, z),
                level=level,
                contraction_index=ring % 3,
                metadata={
                    "macro_ring": ring,
                    "cell_cube_coords": key,
                    "sierpinski_depth": sierpinski_depth_for_ring(ring, max_level),
                    "route_family": "trihex_sierpinski",
                },
            ))
            node_counter += 1
            return cell_id

        def get_cell_id(x: int, y: int, z: int) -> int:
            key = (x, y, z)
            if key in node_id_map:
                return node_id_map[key]
            return -1

        def ring_cells(r: int) -> List[Tuple[int, int, int]]:
            """Enumerate cube-coordinate cells at ring r (r >= 1)."""
            if r == 0:
                return [(0, 0, 0)]
            cells = []
            # Six sides of the hex ring
            # direction vectors for hex neighbours
            directions = [
                (+1, -1, 0), (+1, 0, -1), (0, +1, -1),
                (-1, +1, 0), (-1, 0, +1), (0, -1, +1),
            ]
            x, y, z = -r, r, 0
            for i, d in enumerate(directions):
                for _ in range(r):
                    cells.append((x, y, z))
                    x += d[0]
                    y += d[1]
                    z += d[2]
            return cells

        # ---------- Build hex macro lattice ----------
        for ring in range(level + 1):
            for (x, y, z) in ring_cells(ring):
                add_cell(x, y, z, ring, level)

        # Macro edges: connect neighbouring hex cells
        for (x, y, z) in node_id_map.keys():
            cid = node_id_map[(x, y, z)]
            for dx, dy, dz in [(+1, -1, 0), (+1, 0, -1), (0, +1, -1),
                                (-1, +1, 0), (-1, 0, +1), (0, -1, +1)]:
                nid = get_cell_id(x + dx, y + dy, z + dz)
                if nid >= 0 and nid > cid:
                    edges.append(Edge(cid, nid, edge_type="lateral"))

        # ---------- Internal Sierpinski refinement within each cell ----------
        # Triangle vertices relative to hex cell centre (cube projection)
        # Each macro hex cell is centred at a point; the internal triangle
        # is scaled to fit within the hex cell spacing.
        sqrt3 = np.sqrt(3.0)
        tri_scale = 0.45  # keep triangles small enough to fit in hex cells

        def add_triangle_nodes(
            cx: float, cy: float,
            depth: int,
            cell_key: Tuple[int, int, int],
            macro_id: int,
        ) -> List[int]:
            """Add Sierpinski IFS nodes for a single triangle at (cx,cy)."""
            nonlocal node_counter
            ids = []
            v0 = np.array([cx, cy])
            v1 = np.array([cx + 0.5 * tri_scale, cy - sqrt3 / 2 * tri_scale])
            v2 = np.array([cx - 0.5 * tri_scale, cy - sqrt3 / 2 * tri_scale])
            ids_out = []

            def add_iframe(verts: np.ndarray, d: int) -> None:
                nonlocal node_counter
                if d == 0:
                    for v in verts:
                        key2d = (int(np.round(v[0] * 1e6)), int(np.round(v[1] * 1e6)))
                        k3d = cell_key
                        nid = node_counter
                        node_id_map[f"_tri_{cell_key}_{nid}"] = nid
                        nodes.append(Node(
                            id=nid,
                            position=(float(v[0]), float(v[1])),
                            level=d,
                            contraction_index=0,
                            metadata={
                                "macro_ring": level,
                                "cell_cube_coords": cell_key,
                                "macro_cell_id": macro_id,
                                "sierpinski_depth": d,
                                "route_family": "trihex_sierpinski",
                            },
                        ))
                        node_counter += 1
                        ids_out.append(nid)
                    # edges within this smallest triangle
                    edges.append(Edge(ids_out[-3], ids_out[-2], edge_type="contraction"))
                    edges.append(Edge(ids_out[-2], ids_out[-1], edge_type="contraction"))
                    edges.append(Edge(ids_out[-1], ids_out[-3], edge_type="contraction"))
                    return

                v01 = verts[0] + 0.5 * (verts[1] - verts[0])
                v12 = verts[1] + 0.5 * (verts[2] - verts[1])
                v20 = verts[2] + 0.5 * (verts[0] - verts[2])
                sub_verts = [verts[0], v01, v20, verts[1], v12, verts[2], v20, v12]
                triangles = [
                    np.array([verts[0], v01, v20]),
                    np.array([v01, verts[1], v12]),
                    np.array([v20, v12, verts[2]]),
                    np.array([v01, v12, v20]),
                ]
                for tri in triangles:
                    add_iframe(tri, d - 1)

            add_iframe(np.array([v0, v1, v2]), depth)
            return ids_out

        # Attach internal refinement to each macro cell
        macro_node_ids = list(node_id_map.values())
        for macro_id in macro_node_ids:
            node_obj = nodes[macro_id]
            cx, cy = node_obj.position
            sd = sierpinski_depth_for_ring(node_obj.metadata["macro_ring"], level)
            if sd > 0:
                add_triangle_nodes(cx, cy, sd, node_obj.metadata["cell_cube_coords"], macro_id)

        # Add edges between internal triangle nodes and the macro cell centre
        for macro_id in macro_node_ids:
            node_obj = nodes[macro_id]
            macro_center = node_obj.position
            sd = node_obj.metadata["sierpinski_depth"]
            if sd == 0:
                continue
            # Connect macro node to nearest triangle vertices
            for other_node in nodes:
                if other_node.id == macro_id:
                    continue
                ox, oy = other_node.position
                dist = np.hypot(ox - macro_center[0], oy - macro_center[1])
                if dist < tri_scale * 1.1:
                    edges.append(Edge(macro_id, other_node.id, edge_type="contraction"))

        # ---------- Geometry metadata ----------
        num_macro_cells = len(macro_node_ids)
        boundary_length = 6.0 * level * tri_scale
        area = 0.0

        meta = GeometryMeta(
            fractal_type="trihex_sierpinski",
            hausdorff_dimension=float(self.hausdorff_dimension),
            level=level,
            node_count=len(nodes),
            triangle_count=num_macro_cells,
            boundary_length=float(boundary_length),
            enclosed_area=area,
        )

        return GeometryModel(nodes=nodes, edges=edges, meta=meta)
