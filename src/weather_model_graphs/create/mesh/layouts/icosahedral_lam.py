"""
Regional (LAM) icosahedral meshes: refine an icosahedron only where it can
intersect a region, and crop each level to the spherical convex hull of a set
of points.

EXPERIMENTAL (local integration branch, not part of an upstream PR). Builds on
the icosahedral layout of PR #76 and mirrors neural-lam's
`build_triangular_graph` (rotate_ico, levels, convex hull cropping) without
creating the global mesh at the finest refinement level.
"""

from typing import List, Optional, Tuple

import numpy as np
import scipy.spatial
import trimesh
from scipy.spatial.transform import Rotation


def rotation_between_vectors(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """
    Rotation matrix that rotates `v1` onto `v2` about the axis `v1 x v2`
    (same construction as neural-lam's `graph_utils.rotation_between_vectors`).
    """
    v1 = v1 / np.linalg.norm(v1)
    v2 = v2 / np.linalg.norm(v2)
    axis = np.cross(v1, v2)
    if np.allclose(axis, 0):
        if np.dot(v1, v2) > 0:
            return np.eye(3)
        # anti-parallel: rotate by pi about any axis orthogonal to v1
        ortho = np.cross(v1, [1.0, 0.0, 0.0])
        if np.linalg.norm(ortho) < 1e-8:
            ortho = np.cross(v1, [0.0, 1.0, 0.0])
        return Rotation.from_rotvec(np.pi * ortho / np.linalg.norm(ortho)).as_matrix()
    angle = np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))
    return Rotation.from_rotvec(angle * axis / np.linalg.norm(axis)).as_matrix()


class SphericalConvexHull:
    """
    Convex hull of points on the unit sphere that fit within a hemisphere.

    The points are projected with a gnomonic projection centred on their mean
    direction. Great circles map to straight lines in this projection, so the
    spherical convex hull is exactly the planar convex hull of the projected
    points.
    """

    def __init__(self, xyz: np.ndarray):
        xyz = np.asarray(xyz, dtype=np.float64)
        centre = xyz.mean(axis=0)
        self.centre = centre / np.linalg.norm(centre)
        if np.any(xyz @ self.centre <= 0):
            raise ValueError("points must fit within a hemisphere")
        axis = np.zeros(3)
        axis[np.argmin(np.abs(self.centre))] = 1.0
        e1 = np.cross(self.centre, axis)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(self.centre, e1)
        self._basis = np.stack([e1, e2], axis=1)

        self._hull = scipy.spatial.ConvexHull(self._project(xyz))
        self.vertices = xyz[self._hull.vertices]
        # radius of the spherical cap around `centre` containing the hull
        self.cap_radius = float(np.arccos(np.clip(self.vertices @ self.centre, -1, 1)).max())

    def _project(self, xyz):
        cos_c = xyz @ self.centre
        with np.errstate(divide="ignore", invalid="ignore"):
            return (xyz @ self._basis) / cos_c[:, None]

    def contains(self, xyz: np.ndarray, tol: float = 1e-12) -> np.ndarray:
        xyz = np.asarray(xyz, dtype=np.float64)
        inside = xyz @ self.centre > 0
        proj = self._project(xyz[inside])
        eq = self._hull.equations
        in_hull = np.all(proj @ eq[:, :-1].T + eq[:, -1] <= tol, axis=1)
        result = np.zeros(len(xyz), dtype=bool)
        result[inside] = in_hull
        return result


def _subdivide(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split each triangle into four, placing new vertices at the (normalised)
    edge midpoints. Existing vertices keep their indices, and shared edges
    get a single new vertex.
    """
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    unique_edges, inverse = np.unique(edges, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    midpoints = vertices[unique_edges[:, 0]] + vertices[unique_edges[:, 1]]
    midpoints /= np.linalg.norm(midpoints, axis=1, keepdims=True)

    n_faces = len(faces)
    mid_index = len(vertices) + inverse
    ab, bc, ca = mid_index[:n_faces], mid_index[n_faces : 2 * n_faces], mid_index[2 * n_faces :]
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    new_faces = np.concatenate(
        [
            np.stack([a, ab, ca], axis=1),
            np.stack([ab, b, bc], axis=1),
            np.stack([ca, bc, c], axis=1),
            np.stack([ab, bc, ca], axis=1),
        ]
    )
    return np.concatenate([vertices, midpoints]), new_faces


def _faces_near_cap(vertices, faces, centre, cap_radius, margin=1e-9):
    """Mask of faces whose spherical triangle may intersect the cap."""
    corners = vertices[faces]  # (F, 3, 3)
    face_dir = corners.sum(axis=1)
    face_dir /= np.linalg.norm(face_dir, axis=1, keepdims=True)
    face_radius = np.arccos(np.clip(np.einsum("fkd,fd->fk", corners, face_dir), -1, 1)).max(axis=1)
    dist = np.arccos(np.clip(face_dir @ centre, -1, 1))
    return dist <= cap_radius + face_radius + margin


def _compact(vertices, faces, node_mask=None):
    """Drop unused vertices (or those not in `node_mask`) and reindex faces."""
    if node_mask is None:
        node_mask = np.zeros(len(vertices), dtype=bool)
        node_mask[faces.ravel()] = True
    face_mask = np.all(node_mask[faces], axis=1)
    new_index = np.cumsum(node_mask) - 1
    return vertices[node_mask], new_index[faces[face_mask]]


def create_cropped_icosahedral_meshes(
    splits: int,
    num_levels: int,
    crop_xyz: Optional[np.ndarray] = None,
    base_rotation: Optional[np.ndarray] = None,
    rotate_face_to_point: Optional[np.ndarray] = None,
    rotate_face_index: int = 0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create the `num_levels` finest levels of an icosahedral mesh hierarchy with
    `splits` subdivisions, optionally rotated and cropped to the spherical
    convex hull of `crop_xyz`.

    Only faces that may intersect the hull are subdivided, so the cost scales
    with the size of the region rather than with the global mesh.

    Parameters
    ----------
    splits : int
        Number of times to split the icosahedron.
    num_levels : int
        Number of levels to keep, from the finest upwards.
    crop_xyz : np.ndarray, optional
        (N, 3) unit vectors. Each level is cropped to the faces with all
        corners inside their spherical convex hull, and the nodes of those
        faces (as neural-lam's `subset_mesh_to_chull`).
    base_rotation : np.ndarray, optional
        (3, 3) rotation applied to trimesh's icosphere first, e.g. to match
        another icosahedron orientation.
    rotate_face_to_point : np.ndarray, optional
        If given, rotate the icosahedron so that the centre of face
        `rotate_face_index` lines up with this point (neural-lam's
        `rotate_ico`).

    Returns
    -------
    list of (vertices, faces)
        Coarsest level first.
    """
    assert 1 <= num_levels <= splits + 1
    ico = trimesh.creation.icosphere(subdivisions=0)
    vertices = np.asarray(ico.vertices, dtype=np.float64)
    faces = np.asarray(ico.faces, dtype=np.int64)
    if base_rotation is not None:
        vertices = vertices @ np.asarray(base_rotation).T
    if rotate_face_to_point is not None:
        face_centre = vertices[faces[rotate_face_index]].mean(axis=0)
        face_centre /= np.linalg.norm(face_centre)
        rot = rotation_between_vectors(face_centre, np.asarray(rotate_face_to_point, dtype=np.float64))
        vertices = vertices @ rot.T

    hull = SphericalConvexHull(crop_xyz) if crop_xyz is not None else None

    levels = []
    for level in range(splits + 1):
        if level > 0:
            vertices, faces = _subdivide(vertices, faces)
        if hull is not None:
            faces = faces[_faces_near_cap(vertices, faces, hull.centre, hull.cap_radius)]
        if level >= splits + 1 - num_levels:
            if hull is not None:
                in_hull = np.zeros(len(vertices), dtype=bool)
                used = np.unique(faces)
                in_hull[used] = hull.contains(vertices[used])
                # keep faces with all corners in the hull, then drop nodes that
                # are in no kept face (as neural-lam, whose trimesh.Trimesh
                # removes unreferenced vertices)
                levels.append(_compact(*_compact(vertices, faces, in_hull)))
            else:
                levels.append(_compact(vertices, faces))
    return levels
